"""
Token and latency accounting for model calls, used in cost and latency reports.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

TOKENS_PER_MILLION = 1_000_000


@dataclass(frozen=True)
class UsageRecord:
    """
    Usage of a single model call.

    Attributes:
        model_name: The model that served the call.
        input_tokens: Prompt tokens billed for the call.
        output_tokens: Completion tokens billed for the call.
        latency_seconds: Time the call took.
        billed: False for a self-hosted model, whose tokens are counted but
            not priced.
    """

    model_name: str
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    billed: bool = True


@dataclass(frozen=True)
class UsageSummary:
    """
    Aggregated usage over a group of model calls.

    Attributes:
        call_count: Number of model calls.
        input_tokens: Total prompt tokens.
        output_tokens: Total completion tokens.
        model_latency_seconds: Total time spent waiting for models.
        billed_input_tokens: Prompt tokens from billed (API) models; None
            means all of them.
        billed_output_tokens: Completion tokens from billed models; None
            means all of them.
        by_model: The same totals split by model, in order of first use,
                    so each model can be priced at its own rate.
    """

    call_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    model_latency_seconds: float = 0.0
    billed_input_tokens: int | None = None
    billed_output_tokens: int | None = None
    by_model: tuple[ModelUsage, ...] = ()

    @classmethod
    def from_records(cls, records: Iterable[UsageRecord]) -> UsageSummary:
        """
        Aggregate individual call records.

        Args:
            records: The records to aggregate.

        Returns:
            UsageSummary: Totals across all records.
        """
        record_list = list(records)
        return cls(
            call_count=len(record_list),
            input_tokens=sum(record.input_tokens for record in record_list),
            output_tokens=sum(record.output_tokens for record in record_list),
            model_latency_seconds=sum(
                record.latency_seconds for record in record_list),
            billed_input_tokens=sum(
                record.input_tokens for record in record_list
                if record.billed),
            billed_output_tokens=sum(
                record.output_tokens for record in record_list
                if record.billed),
            by_model=_usage_by_model(record_list),
        )


@dataclass(frozen=True)
class ModelUsage:
    """
    Usage of one model within a run.

    Attributes:
        model_name: The model.
        billed: False for a self-hosted model (tokens counted, not priced).
        call_count: Number of calls.
        input_tokens: Prompt tokens.
        output_tokens: Completion tokens.
    """

    model_name: str
    billed: bool
    call_count: int
    input_tokens: int
    output_tokens: int


def _usage_by_model(records: list[UsageRecord]) -> tuple[ModelUsage, ...]:
    """
    Total the records per model, keeping the order of first use.

    Args:
        records: The call records.

    Returns:
        tuple[ModelUsage, ...]: One entry per (model, billed) pair.
    """
    totals: dict[tuple[str, bool], list[int]] = {}
    for record in records:
        entry = totals.setdefault(
            (record.model_name, record.billed),
            [0, 0, 0]
        )
        entry[0] += 1
        entry[1] += record.input_tokens
        entry[2] += record.output_tokens
    return tuple(
        ModelUsage(name, billed, calls, input_tokens, output_tokens)
        for (name, billed), (calls, input_tokens, output_tokens)
        in totals.items()
    )


@dataclass(frozen=True)
class ModelPricing:
    """
    Per-token prices, manually provided since provider prices change over time.

    Attributes:
        input_cost_per_million_tokens: Price in USD per million prompt tokens.
        output_cost_per_million_tokens: Price in USD per million completion
                                        tokens.
    """

    input_cost_per_million_tokens: float
    output_cost_per_million_tokens: float

    def cost_of(self, usage: UsageSummary) -> float:
        """
        Compute the cost of aggregated usage.

        Only billed tokens are priced: a self-hosted model's calls cost
        nothing per token, so a run that mixes it with an API model is
        charged only for the API model.

        Args:
            usage: The usage to price.

        Returns:
            float: The cost in USD.
        """
        input_tokens = (
            usage.input_tokens if usage.billed_input_tokens is None
            else usage.billed_input_tokens
        )
        output_tokens = (
            usage.output_tokens if usage.billed_output_tokens is None
            else usage.billed_output_tokens
        )
        return (
            input_tokens * self.input_cost_per_million_tokens
            + output_tokens * self.output_cost_per_million_tokens
        ) / TOKENS_PER_MILLION


@dataclass(frozen=True)
class PriceList:
    """
    Token prices per model, for runs that mix models.

    Attributes:
        default: Price for any billed model not listed in ``per_model``;
            None leaves such models unpriced.
        per_model: Prices for specific model names.
    """

    default: ModelPricing | None = None
    per_model: Mapping[str, ModelPricing] = field(default_factory=dict)

    def price_for(self, model_name: str) -> ModelPricing | None:
        """
        Look up a model's price.

        Args:
            model_name: The model.

        Returns:
            ModelPricing | None: Its price, or None if none was given.
        """
        return self.per_model.get(model_name, self.default)

    def cost_of_model(self, model_usage: ModelUsage) -> float | None:
        """
        Price one model's usage.

        Args:
            model_usage: The model's totals.

        Returns:
            float | None: USD; 0.0 for a self-hosted model; None if the
                model is billed but has no price.
        """
        if not model_usage.billed:
            return 0.0
        pricing = self.price_for(model_usage.model_name)
        if pricing is None:
            return None
        return pricing.cost_of(UsageSummary(
            input_tokens=model_usage.input_tokens,
            output_tokens=model_usage.output_tokens,
        ))

    def cost_of(self, usage: UsageSummary) -> float | None:
        """
        Price a whole run, model by model.

        Args:
            usage: The run's usage (with its per-model split).

        Returns:
            float | None: Total USD, or None if any billed model is unpriced.
        """
        costs = [self.cost_of_model(entry) for entry in usage.by_model]
        if any(cost is None for cost in costs):
            return None
        return sum(costs)


class UsageTracker:
    """
    Append-only log of model calls, shared by every model in one pipeline.

    Callers take a ``mark`` before a unit of work and ``summarize`` from that
    mark afterwards, yielding per-circuit usage without resetting shared state.
    """

    def __init__(self) -> None:
        """
        Create an empty tracker.
        """
        self._records: list[UsageRecord] = []

    def record(self, usage_record: UsageRecord) -> None:
        """
        Append the usage of one model call.

        Args:
            usage_record: The call to record.

        Returns:
            None.
        """
        self._records.append(usage_record)

    def mark(self) -> int:
        """
        Return a position marker for later use with ``summarize``.

        Returns:
            int: The number of calls recorded so far.
        """
        return len(self._records)

    def summarize(self, since_mark: int = 0) -> UsageSummary:
        """
        Aggregate the calls recorded since a marker.

        Args:
            since_mark: A value previously returned by ``mark``;
                        0 covers every call.

        Returns:
            UsageSummary: Totals for the calls after the marker.
        """
        return UsageSummary.from_records(self._records[since_mark:])

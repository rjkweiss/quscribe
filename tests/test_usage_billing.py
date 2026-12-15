"""
Mixed runs (a self-hosted parser with an API verifier) are priced only for
the API model's tokens.
"""

from quscribe.core.usage import ModelPricing, UsageRecord, UsageSummary, UsageTracker
from quscribe.llm.factory import ModelProvider, ModelSpec, create_vision_model


def test_only_billed_tokens_are_priced() -> None:
    tracker = UsageTracker()
    tracker.record(UsageRecord("qwen-lora_r2", 5_000, 500, 1.0, billed=False))
    tracker.record(UsageRecord("claude-sonnet-5-5", 2_000, 1_000, 2.0))
    usage = tracker.summarize()
    assert (usage.input_tokens, usage.output_tokens) == (7_000, 1_500)
    assert (usage.billed_input_tokens, usage.billed_output_tokens) == (
        2_000, 1_000
    )
    pricing = ModelPricing(2.0, 10.0)
    assert pricing.cost_of(usage) == (2_000 * 2.0 + 1_000 * 10.0) / 1e6


def test_summary_without_billing_split_prices_everything() -> None:
    usage = UsageSummary(call_count=1, input_tokens=1_000, output_tokens=100)
    assert ModelPricing(2.0, 10.0).cost_of(usage) == (2_000 + 1_000) / 1e6


def test_self_hosted_provider_is_not_billed() -> None:
    tracker = UsageTracker()
    local = create_vision_model(
        ModelSpec(ModelProvider.OLLAMA, "qwen-lora_r2",
                  "http://localhost:8002/v1"),
        tracker,
        1_000,
    )
    assert local._billed is False


def test_mixed_run_is_priced_model_by_model() -> None:
    from quscribe.core.usage import PriceList

    tracker = UsageTracker()
    tracker.record(UsageRecord("qwen-lora_r2", 5_000, 500, 1.0, billed=False))
    tracker.record(UsageRecord("claude-sonnet-5-5", 2_000, 1_000, 2.0))
    tracker.record(UsageRecord("claude-sonnet-5-5", 1_000, 1_000, 2.0))
    tracker.record(UsageRecord("gpt-6.2-sol", 1_000, 0, 1.0))
    usage = tracker.summarize()
    assert [(m.model_name, m.call_count) for m in usage.by_model] == [
        ("qwen-lora_r2", 1), ("claude-sonnet-5-5", 2), ("gpt-6.2-sol", 1)
    ]

    sonnet_only = PriceList(per_model={
        "claude-sonnet-5-5": ModelPricing(2.0, 10.0)
    })
    assert sonnet_only.cost_of(usage) is None  # the GPT model is unpriced

    prices = PriceList(
        default=ModelPricing(1.0, 1.0),
        per_model={"claude-sonnet-5-5": ModelPricing(2.0, 10.0)},
    )
    expected = (3_000 * 2 + 2_000 * 10) / 1e6 + 1_000 * 1 / 1e6
    assert abs(prices.cost_of(usage) - expected) < 1e-12

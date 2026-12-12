"""Tests for evaluation metrics."""

from dataclasses import replace

import pytest

from quscribe.core.models import TrustLabel
from quscribe.evaluation.metrics import (
    BinaryConfusion,
    ItemEvaluation,
    summarize_configuration,
)


def make_evaluation(
    is_correct: bool,
    label: TrustLabel,
    cost_usd: float | None = 0.01
) -> ItemEvaluation:
    """
    Build an item evaluation with the fields metrics depend on.

    Args:
        is_correct: Whether the circuit matched the reference.
        label: The assigned trust label.
        cost_usd: The item cost, or None without pricing.

    Returns:
        ItemEvaluation: The evaluation.
    """
    return ItemEvaluation(
        configuration_name="test",
        item_id="item",
        fidelity=1.0 if is_correct else 0.2,
        is_correct=is_correct,
        label=label,
        repair_iterations=0,
        model_calls=4,
        input_tokens=100,
        output_tokens=50,
        latency_seconds=2.0,
        cost_usd=cost_usd,
        error_message=None,
    )


def test_confusion_precision_recall_and_inversion() -> None:
    """
    Precision and recall follow their definitions, and inversion swaps classes.

    Args:
        None.

    Returns:
        None.
    """
    confusion = BinaryConfusion.from_outcomes(
        [True, True, False, False],
        [True, False, False, True]
    )

    assert confusion.precision == pytest.approx(0.5)
    assert confusion.recall == pytest.approx(0.5)
    inverted = confusion.inverted()
    assert inverted.true_positives == confusion.true_negatives
    assert inverted.false_negatives == confusion.false_positives


def test_summary_reports_verifier_metrics_and_cost() -> None:
    """
    A trustworthy verifier yields perfect verified precision and
    flagged recall.

    Args:
        None.

    Returns:
        None.
    """
    evaluations = [
        make_evaluation(True, TrustLabel.VERIFIED),
        make_evaluation(True, TrustLabel.FLAGGED),
        make_evaluation(False, TrustLabel.FLAGGED),
    ]

    summary = summarize_configuration(
        "test",
        evaluations,
        include_verifier_metrics=True
    )

    assert summary.accuracy == pytest.approx(2 / 3)
    assert summary.verified_precision == pytest.approx(1.0)
    assert summary.verified_recall == pytest.approx(0.5)
    assert summary.flagged_recall == pytest.approx(1.0)
    assert summary.mean_cost_usd == pytest.approx(0.01)


def test_oracle_summary_omits_verifier_metrics_and_partial_cost() -> None:
    """
    Oracle runs report no verifier metrics, and partial pricing reports
    no cost.

    Args:
        None.

    Returns:
        None.
    """
    evaluations = [make_evaluation(True, TrustLabel.VERIFIED, cost_usd=None)]
    summary = summarize_configuration(
        "oracle",
        evaluations,
        include_verifier_metrics=False
    )

    assert summary.verified_precision is None
    assert summary.flagged_recall is None
    assert summary.mean_cost_usd is None


def test_abstentions_and_answerable_accuracy() -> None:
    """
    Without text, items that require text leave answerable accuracy and
    count as justified abstentions; with text, every item is answerable.
    Abstentions are not counted as errors.

    Args:
        None.

    Returns:
        None.
    """
    answered = make_evaluation(True, TrustLabel.VERIFIED)
    abstained_on_text_item = replace(
        make_evaluation(False, TrustLabel.FLAGGED),
        requires_text=True,
        abstained=True,
        error_message="The figure does not fully specify the circuit: L, R",
    )
    failed = replace(
        make_evaluation(False, TrustLabel.FLAGGED),
        error_message="No valid answer after 3 attempt(s).",
    )
    evaluations = [answered, abstained_on_text_item, failed]

    without_text = summarize_configuration(
        "image_only", evaluations, True, uses_text_context=False
    )
    assert without_text.accuracy == pytest.approx(1 / 3)
    assert without_text.answerable_accuracy == pytest.approx(1 / 2)
    assert without_text.abstention_count == 1
    assert without_text.justified_abstention_count == 1
    assert without_text.error_count == 1

    with_text = summarize_configuration(
        "image_and_text", evaluations, True, uses_text_context=True
    )
    assert with_text.answerable_accuracy == pytest.approx(1 / 3)
    assert with_text.justified_abstention_count == 0

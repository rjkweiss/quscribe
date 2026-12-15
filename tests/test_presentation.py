"""
Tests for formatting pipeline results for the web demo.
"""

from dataclasses import fields

from quscribe.app.presentation import (
    ResultView,
    build_result_view,
    format_label_html,
    format_repair_markdown,
    format_report_markdown,
)
from quscribe.core.models import (
    CheckResult,
    CheckStatus,
    PipelineResult,
    RepairStep,
    TrustLabel,
    VerificationReport,
)
from quscribe.core.usage import UsageSummary

# Must match the order of the `outputs` list in quscribe/app/gradio_app.py.
EXPECTED_OUTPUT_ORDER = (
    "label_html", "qasm", "circuit_image", "source_code",
    "report_markdown", "repair_markdown", "usage_markdown",
    "matrix_markdown",
)


def make_result(
    report: VerificationReport | None,
    error_message: str | None = None,
) -> PipelineResult:
    """
    Build a pipeline result with no transcription or code,
    as after an early failure.

    Args:
        report: The verification report, or None.
        error_message: Why the run stopped, if it did.

    Returns:
        PipelineResult: The result.
    """
    return PipelineResult(
        label=report.label if report else TrustLabel.FLAGGED,
        parsed=None,
        generated=None,
        report=report,
        repair_steps=(),
        usage=UsageSummary(
            call_count=2,
            input_tokens=1500,
            output_tokens=300,
            model_latency_seconds=4.2,
        ),
        wall_clock_seconds=5.0,
        error_message=error_message,
    )


def test_output_order_matches_web_app_components() -> None:
    """
    Reordering ResultView fields must match web_app.py's outputs list.

    Args:
        None.

    Returns:
        None.
    """
    assert (
        tuple(field_info.name for field_info in fields(ResultView))
        == EXPECTED_OUTPUT_ORDER
    )


def test_pipe_in_summary_does_not_break_the_table() -> None:
    """
    A "|" in a summary is escaped; discrepancies appear below the table.

    Args:
        None.

    Returns:
        None.
    """
    report = VerificationReport.from_check_results(
            [
                CheckResult(
                    "check",
                    CheckStatus.FAILED,
                    "differs | see below",
                    ("missing cx",),
                )
            ]
    )
    markdown = format_report_markdown(report)
    assert "differs \\| see below" in markdown
    assert "- [check] missing cx" in markdown


def test_failed_run_shows_escaped_reason_and_placeholders() -> None:
    """
    An early failure shows its reason safely and placeholders instead of empty
    panels.

    Args:
        None.

    Returns:
        None.
    """
    view = build_result_view(
        make_result(report=None, error_message="model <unavailable>")
    )
    assert "Stopped early: model &lt;unavailable&gt;" in view.label_html
    assert view.qasm == "" and view.circuit_image is None
    assert view.report_markdown.startswith("Not produced")
    assert view.repair_markdown == "No repairs were made."
    assert "- Model calls: 2" in view.usage_markdown


def test_verified_run_shows_verified_badge() -> None:
    """
    A verified report produces the verified badge.

    Args:
        None.

    Returns:
        None.
    """
    report = VerificationReport.from_check_results(
        [CheckResult("check", CheckStatus.PASSED, "Matches.")]
    )
    assert "Verified" in build_result_view(make_result(report)).label_html


def test_usage_panel_names_the_model_behind_each_role() -> None:
    """
    The cost-and-time panel starts with the models used, then the
    usage figures.

    Args:
        None.

    Returns:
        None.
    """
    roles = {
        "Transcription and repair": "qwen3.5:9b (ollama)",
        "Verification": "claude-opus-5-5 (anthropic)",
    }
    view = build_result_view(make_result(report=None), roles)
    assert view.usage_markdown.startswith(
        "**Models used**\n"
        "- Transcription and repair: qwen3.5:9b (ollama)"
    )
    assert "- Verification: claude-opus-5-5 (anthropic)" in view.usage_markdown
    assert "- Model calls: 2" in view.usage_markdown


def test_repair_history_says_when_repair_changed_nothing() -> None:
    step = RepairStep(
        iteration=1,
        addressed_discrepancies=("[behavioral: paper claims] QFT expected",),
        revised_qasm="OPENQASM 3.0;",
        label_after_repair=TrustLabel.FLAGGED,
        changed_circuit=False,
    )

    assert "no change" in format_repair_markdown([step])


def test_report_lists_what_each_check_tested() -> None:
    """
    Evidence lines (e.g. each paper claim and its simulated value) appear
    under the table, so a passing check shows what it confirmed.

    Args:
        None.

    Returns:
        None.
    """
    report = VerificationReport.from_check_results([
        CheckResult(
            "behavioral: paper claims",
            CheckStatus.PASSED,
            "All 1 paper claims hold in simulation.",
            evidence=("✓ holds: controlled-V: fidelity 1.0000 with csx",),
        )
    ])
    markdown = format_report_markdown(report)
    assert "**What behavioral: paper claims tested**" in markdown
    assert "- ✓ holds: controlled-V: fidelity 1.0000 with csx" in markdown
    assert "Discrepancies" not in markdown


def test_cost_tab_shows_the_cost_per_model() -> None:
    """
    With prices, the cost tab shows the total and each model's share; a
    self-hosted model costs $0; without prices it says how to set them.

    Args:
        None.

    Returns:
        None.
    """
    from quscribe.app.presentation import format_usage_markdown
    from quscribe.core.usage import (
        ModelPricing,
        PriceList,
        UsageRecord,
        UsageSummary,
    )

    usage = UsageSummary.from_records([
        UsageRecord("qwen-lora_r2", 4_000, 400, 1.0, billed=False),
        UsageRecord("claude-sonnet-5-5", 10_000, 2_000, 2.0),
    ])
    prices = PriceList(default=ModelPricing(2.0, 10.0))
    markdown = format_usage_markdown(usage, 3.5, None, prices)
    assert "**Cost: $0.0400**" in markdown
    assert "qwen-lora_r2: 1 calls, 4,000 in / 400 out: $0 (self-hosted)" in (
        markdown
    )
    assert "claude-sonnet-5-5: 1 calls, 10,000 in / 2,000 out: $0.0400" in (
        markdown
    )
    assert "Start the app with `--input-price`" in format_usage_markdown(
        usage, 3.5
    )


def test_abstention_gets_its_own_badge() -> None:
    """
    An abstention shows the Abstained badge and the missing detail,
    not the Flagged badge or "Stopped early".
    """
    result = make_result(
        None,
        "The figure does not fully specify the circuit: L is not defined.",
    )
    result = PipelineResult(
        **{
            field_info.name: getattr(result, field_info.name)
            for field_info in fields(result)
        } | {"abstained": True}
    )
    label_html = build_result_view(result).label_html
    assert "Abstained" in label_html
    assert "L is not defined" in label_html
    assert "Flagged" not in label_html
    assert "Stopped early" not in label_html


def test_failure_still_shows_flagged_and_stopped_early() -> None:
    """
    A run that failed for another reason keeps the Flagged badge.
    """
    label_html = format_label_html(TrustLabel.FLAGGED, "Invalid QASM.")
    assert "Flagged" in label_html
    assert "Stopped early: Invalid QASM." in label_html


def test_badge_text_keeps_its_colour_in_dark_theme() -> None:
    """
    The message and the detail line each carry the badge's text colour,
    so a dark theme cannot turn them light on the light badge.
    """
    label_html = format_label_html(TrustLabel.FLAGGED, "Invalid QASM.")
    assert label_html.count("color:#7c2d12 !important") == 3

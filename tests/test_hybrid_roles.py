"""
Hybrid runs: a separate repair model, per-role reasoning effort, and
per-model prices for evaluation.
"""

import pytest
from fakes import CallbackVisionModel, fenced
from test_pipeline import (
    BELL_QASM,
    MISREAD_QASM,
    REPAIR_MARKER,
    bell_input,
    make_responder,
)

from quscribe.cli import (
    _price_list_from_arguments,
    _settings_from_arguments,
    build_argument_parser,
)
from quscribe.core.models import TrustLabel
from quscribe.core.usage import ModelPricing, UsageTracker
from quscribe.errors import ConfigurationError
from quscribe.llm.factory import ModelProvider, ModelSpec, create_vision_model
from quscribe.pipeline.builder import PipelineBuilder
from quscribe.pipeline.settings import PipelineSettings

QWEN_URL = "http://localhost:8001/v1"


def test_repair_role_and_effort_are_listed() -> None:
    """
    With a repair model, reading and repair are listed apart, with efforts.
    """
    settings = PipelineSettings(
        primary_model=ModelSpec(ModelProvider.OLLAMA, "qwen-lora", QWEN_URL),
        generator_model=ModelSpec(
            ModelProvider.ANTHROPIC, "claude-sonnet-5-5", effort="high"
        ),
        verifier_model=ModelSpec(
            ModelProvider.OPENAI, "gpt-6.3-astra", effort="medium"
        ),
        repair_model=ModelSpec(
            ModelProvider.ANTHROPIC, "claude-sonnet-5-5", effort="high"
        ),
    )
    assert settings.model_roles() == {
        "Transcription": "qwen-lora (ollama)",
        "Code generation": "claude-sonnet-5-5 (anthropic, effort high)",
        "Verification": "gpt-6.3-astra (openai, effort medium)",
        "Repair": "claude-sonnet-5-5 (anthropic, effort high)",
    }


def test_repair_runs_on_the_repair_model() -> None:
    """
    The reading model misreads and cannot fix it; the repair model can.
    """
    misread = make_responder(MISREAD_QASM)

    def reader(system_prompt, messages):
        if REPAIR_MARKER in messages[0].text:
            return fenced("qasm", MISREAD_QASM)  # Would repeat the mistake.
        return misread(system_prompt, messages)

    repair_calls = []

    def repairer(system_prompt, messages):
        repair_calls.append(messages[0].text)
        return misread(system_prompt, messages)

    tracker = UsageTracker()
    reading_model = CallbackVisionModel(reader, tracker)
    verifier_model = CallbackVisionModel(make_responder(BELL_QASM), tracker)
    repair_model = CallbackVisionModel(repairer, tracker)
    result = PipelineBuilder(
        PipelineSettings(max_repair_iterations=2),
        reading_model,
        verifier_model,
        tracker,
        repair_model=repair_model,
    ).build().run(bell_input())

    assert result.label is TrustLabel.VERIFIED
    assert len(result.repair_steps) == 1
    assert any(REPAIR_MARKER in text for text in repair_calls)


def parse(*flags):
    return build_argument_parser().parse_args(
        ["evaluate", "--manifest", "m.jsonl", *flags]
    )


def test_cli_builds_hybrid_roles() -> None:
    """
    Reader, writer, checker and repairer can each be set, with efforts.
    """
    settings = _settings_from_arguments(parse(
        "--provider", "ollama", "--model", "qwen-lora",
        "--base-url", QWEN_URL,
        "--generator-provider", "anthropic",
        "--generator-model", "claude-sonnet-5-5",
        "--generator-effort", "high",
        "--verifier-provider", "openai",
        "--verifier-model", "gpt-6.3-astra",
        "--verifier-effort", "medium",
        "--repair-provider", "anthropic",
        "--repair-model", "claude-sonnet-5-5",
    ))
    assert settings.primary_model == ModelSpec(
        ModelProvider.OLLAMA, "qwen-lora", QWEN_URL
    )
    assert settings.verifier_model == ModelSpec(
        ModelProvider.OPENAI, "gpt-6.3-astra", effort="medium"
    )
    assert settings.repair_model == ModelSpec(
        ModelProvider.ANTHROPIC, "claude-sonnet-5-5"
    )


def test_effort_alone_copies_the_primary_model() -> None:
    """
    An effort flag without a model gives that role the primary model at the
    new effort; no flags at all keep the role on the primary model.
    """
    settings = _settings_from_arguments(parse(
        "--model", "claude-sonnet-5-5", "--verifier-effort", "low",
    ))
    assert settings.verifier_model == ModelSpec(
        ModelProvider.ANTHROPIC, "claude-sonnet-5-5", effort="low"
    )
    assert settings.generator_model is None
    assert settings.repair_model is None


def test_effort_reaches_each_provider(monkeypatch) -> None:
    """
    Claude gets output_config.effort, OpenAI gets reasoning_effort, and a
    self-hosted model refuses an effort.
    """
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    tracker = UsageTracker()
    claude = create_vision_model(
        ModelSpec(ModelProvider.ANTHROPIC, "claude-sonnet-5-5", effort="high"),
        tracker, 4096,
    )
    astra = create_vision_model(
        ModelSpec(ModelProvider.OPENAI, "gpt-6.3-astra", effort="medium"),
        tracker, 4096,
    )
    plain = create_vision_model(
        ModelSpec(ModelProvider.OPENAI, "gpt-6.3-astra"), tracker, 4096,
    )
    assert claude._extra_body == {"output_config": {"effort": "high"}}
    assert astra._extra_body == {"reasoning_effort": "medium"}
    assert plain._extra_body is None
    with pytest.raises(ConfigurationError, match="hosted models only"):
        create_vision_model(
            ModelSpec(ModelProvider.OLLAMA, "qwen-lora", effort="low"),
            tracker, 4096,
        )


def test_evaluate_accepts_per_model_prices() -> None:
    """
    A mixed run prices each billed model at its own rate.
    """
    prices = _price_list_from_arguments(parse(
        "--price", "claude-sonnet-5-5=2,10",
        "--price", "gpt-6.3-astra=8,40",
    ))
    assert prices.price_for("gpt-6.3-astra") == ModelPricing(8, 40)
    assert prices.price_for("claude-sonnet-5-5") == ModelPricing(2, 10)

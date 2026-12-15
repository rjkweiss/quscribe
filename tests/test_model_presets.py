"""
Tests for the app's quick-choice model presets.
"""

from quscribe.app.gradio_app import (
    DEFAULT_QWEN_BASE_URL,
    DEFAULT_QWEN_LORA_URL,
    MODEL_PRESETS,
    QWEN_BASE_URL_VARIABLE,
    QWEN_LORA_URL_VARIABLE,
    QuScribeWebApp,
    build_model_presets,
    preset_matching,
)
from quscribe.llm.factory import ModelProvider, ModelSpec
from quscribe.pipeline.settings import PipelineSettings


def test_presets_cover_current_hosted_models():
    names = {spec.model_name for spec in MODEL_PRESETS.values()}
    assert {
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "gpt-6.2-astra",
        "gpt-6.2-sol",
        "gpt-6.1-terra",
    } <= names


def test_qwen_presets_point_at_vllm_servers_by_default():
    presets = build_model_presets({})
    base = presets["Qwen3.5 9B base (vLLM)"]
    lora = presets["Qwen3.5 9B + LoRA (vLLM)"]
    assert (base.provider, base.model_name, base.base_url) == (
        ModelProvider.OLLAMA, "qwen-base", DEFAULT_QWEN_BASE_URL
    )
    assert (lora.provider, lora.model_name, lora.base_url) == (
        ModelProvider.OLLAMA, "qwen-lora", DEFAULT_QWEN_LORA_URL
    )


def test_qwen_server_urls_can_be_overridden():
    presets = build_model_presets({
        QWEN_BASE_URL_VARIABLE: "http://pod:9000/v1",
        QWEN_LORA_URL_VARIABLE: "http://pod:9001/v1",
    })
    assert presets["Qwen3.5 9B base (vLLM)"].base_url == "http://pod:9000/v1"
    assert presets["Qwen3.5 9B + LoRA (vLLM)"].base_url == "http://pod:9001/v1"


def test_preset_matching_needs_provider_and_name():
    assert preset_matching(ModelProvider.OLLAMA, "qwen-lora") is not None
    assert preset_matching(ModelProvider.OPENAI, "qwen-lora") is None
    assert preset_matching(ModelProvider.OLLAMA, "something-else") is None


def test_primary_model_keeps_the_vllm_preset_url():
    app = QuScribeWebApp(PipelineSettings())
    spec = app._model_spec_for(ModelProvider.OLLAMA, " qwen-lora ")
    assert spec.base_url == MODEL_PRESETS["Qwen3.5 9B + LoRA (vLLM)"].base_url


def test_other_models_keep_the_old_url_rule():
    settings = PipelineSettings(
        primary_model=ModelSpec(
            ModelProvider.OPENAI, "gpt-6.2-sol", "http://proxy/v1"
        )
    )
    app = QuScribeWebApp(settings)
    same = app._model_spec_for(ModelProvider.OPENAI, "gpt-6.1-terra")
    other = app._model_spec_for(ModelProvider.ANTHROPIC, "claude-sonnet-5-5")
    assert same.base_url == "http://proxy/v1"
    assert other.base_url is None

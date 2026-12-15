"""
Gradio web demo: upload a figure, get Qiskit code, a verification report and
a trust label.
"""
import os
from collections.abc import Mapping
from dataclasses import replace

import gradio
import matplotlib

from quscribe.app.presentation import build_result_view
from quscribe.core.images import ImagePayload
from quscribe.core.models import CircuitInput
from quscribe.core.usage import PriceList
from quscribe.errors import ConfigurationError, InvalidInputError
from quscribe.llm.factory import ModelProvider, ModelSpec
from quscribe.pipeline.builder import PipelineBuilder
from quscribe.pipeline.settings import PipelineSettings

PROVIDER_CHOICES = [provider.value for provider in ModelProvider]
# vLLM servers for the fine-tuning comparison, as started by
# tools/finetune/gpu/serve_vllm.sh (qwen-base on 8000, qwen-lora on 8001).
# Override with these environment variables when they run elsewhere, e.g.
# behind an SSH tunnel to the GPU pod.
QWEN_BASE_URL_VARIABLE = "QUSCRIBE_QWEN_BASE_URL"
QWEN_LORA_URL_VARIABLE = "QUSCRIBE_QWEN_LORA_URL"
DEFAULT_QWEN_BASE_URL = "http://localhost:8000/v1"
DEFAULT_QWEN_LORA_URL = "http://localhost:8001/v1"


def build_model_presets(
    environment: Mapping[str, str] | None = None
) -> dict[str, ModelSpec]:
    """
    Build the quick-choice models shown in the app.

    Hosted models are the current Anthropic and OpenAI models (GPT-6.1 Terra
    and newer). The two vLLM presets serve the base and LoRA fine-tuned
    Qwen3.5-9B through the self-hosted provider, so their tokens are counted
    but not priced. Any other model can still be typed in.

    Args:
        environment: Variables to read server URLs from; None reads the
            process environment.

    Returns:
        dict[str, ModelSpec]: Preset label to model specification, in menu
        order.
    """
    environment = os.environ if environment is None else environment
    base_url = environment.get(QWEN_BASE_URL_VARIABLE) or DEFAULT_QWEN_BASE_URL
    lora_url = environment.get(QWEN_LORA_URL_VARIABLE) or DEFAULT_QWEN_LORA_URL
    return {
        "Claude Opus 5.5": ModelSpec(
            ModelProvider.ANTHROPIC, "claude-opus-5-5"),
        "Claude Sonnet 5.5": ModelSpec(
            ModelProvider.ANTHROPIC,
            "claude-sonnet-5-5"
        ),
        "GPT-6.3 Astra": ModelSpec(ModelProvider.OPENAI, "gpt-6.3-astra"),
        "GPT-6.2 Astra": ModelSpec(ModelProvider.OPENAI, "gpt-6.2-astra"),
        "GPT-6.2 Sol": ModelSpec(ModelProvider.OPENAI, "gpt-6.2-sol"),
        "GPT-6.1 Terra": ModelSpec(ModelProvider.OPENAI, "gpt-6.1-terra"),
        "Qwen3.5 9B base (vLLM)": ModelSpec(
            ModelProvider.OLLAMA,
            "qwen-base",
            base_url
        ),
        "Qwen3.5 9B + LoRA (vLLM)": ModelSpec(
            ModelProvider.OLLAMA,
            "qwen-lora",
            lora_url
        ),
        "Qwen3.5 9B (local, Ollama)": ModelSpec(
            ModelProvider.OLLAMA,
            "qwen3.5:9b"
        ),
    }


MODEL_PRESETS = build_model_presets()

SAME_AS_TRANSCRIPTION_MODEL = "Same as the transcription model"
VERIFIER_CHOICES = [SAME_AS_TRANSCRIPTION_MODEL, *MODEL_PRESETS]

MAX_REPAIR_ITERATIONS_IN_UI = 5
# Lets the Matrices tab render $$...$$ (display) and $...$ (inline) as LaTeX.
LATEX_DELIMITERS = [
    {"left": "$$", "right": "$$", "display": True},
    {"left": "$", "right": "$", "display": False},
]
APP_INTRODUCTION = (
    "# QuScribe\n"
    "Turn a quantum circuit figure from a paper into Qiskit code, and see "
    "whether the code can be trusted. Adding the caption and nearby paper "
    "text lets QuScribe test the paper's own claims against a simulation of "
    "the code."
)


def preset_matching(
    provider: ModelProvider,
    model_name: str | None
) -> ModelSpec | None:
    """
    Find the preset with this provider and model name.

    Args:
        provider: The selected provider.
        model_name: The model name from the text box, or None.

    Returns:
        ModelSpec | None: The matching preset, or None if none matches.
    """
    for spec in MODEL_PRESETS.values():
        if spec.provider is provider and spec.model_name == model_name:
            return spec
    return None


class QuScribeWebApp:
    """
    Builds the Gradio interface and runs the pipeline for each request."""

    def __init__(
        self,
        base_settings: PipelineSettings,
        prices: PriceList | None = None
    ) -> None:
        """
        Create the app.

        Args:
            base_settings: Defaults for the controls and settings the
                UI does not expose.
            prices: Token prices for the cost shown with each result; None
                shows tokens only.
        """
        self._base_settings = base_settings
        self._prices = prices

    def convert(
        self,
        figure_path: str | None,
        caption: str,
        paper_text: str,
        provider_value: str,
        model_name: str,
        use_text_context: bool,
        max_repair_iterations: float,
        verifier_choice: str,
        generator_choice: str,
    ) -> tuple:
        """
        Run the pipeline for one request; Gradio calls this on button click.

        A fresh pipeline is built per request, so concurrent users never
        share state.

        Args:
            figure_path: Path of the uploaded figure, or None if
                nothing was uploaded.
            caption: The figure caption.
            paper_text: Relevant paper passages.
            provider_value: The selected provider's value.
            model_name: The model name; blank uses the provider default.
            use_text_context: Whether to send the caption and paper text.
            max_repair_iterations: Repair budget from the slider.
            verifier_choice: A preset name for the verifier model, or the
                same-model option. It replaces any verifier given on the
                command line.
            generator_choice: A preset name for the code-generation model, or
                the same-model option.

        Returns:
            tuple: Values for the output components, in ``ResultView``
                    field order.

        Raises:
            gradio.Error: If the input or settings are invalid.
        """
        if not figure_path:
            raise gradio.Error("Upload a circuit figure to convert.")

        settings = replace(
            self._base_settings,
            primary_model=self._model_spec_for(
                ModelProvider(provider_value),
                model_name
            ),
            use_text_context=use_text_context,
            max_repair_iterations=int(max_repair_iterations),
            generator_model=MODEL_PRESETS.get(generator_choice),
            verifier_model=MODEL_PRESETS.get(verifier_choice),
        )

        try:
            pipeline = PipelineBuilder.from_settings(settings).build()
            circuit_input = CircuitInput(
                ImagePayload.from_file(figure_path),
                caption,
                paper_text
            )
        except (ConfigurationError, InvalidInputError) as error:
            raise gradio.Error(str(error)) from error

        return build_result_view(
            pipeline.run(circuit_input),
            settings.model_roles(),
            self._prices,
        ).as_outputs()

    def build_interface(self) -> gradio.Blocks:
        """
        Lay out the interface.

        Returns:
            gradio.Blocks: The interface, ready to launch.
        """
        defaults = self._base_settings
        with gradio.Blocks(title="QuScribe") as interface:
            gradio.Markdown(APP_INTRODUCTION)
            with gradio.Row():
                with gradio.Column(scale=1):
                    figure_input = gradio.Image(
                        type="filepath",
                        label="Circuit figure"
                    )
                    caption_input = gradio.Textbox(
                        label="Figure caption (optional)",
                        lines=2
                    )
                    paper_text_input = gradio.Textbox(
                        label="Paper text about the circuit (optional)",
                        lines=6,
                    )
                    with gradio.Accordion("Model settings", open=False):
                        preset_input = gradio.Dropdown(
                            choices=list(MODEL_PRESETS),
                            value=None,
                            label="Quick choice of transcription model"
                        )
                        provider_input = gradio.Dropdown(
                            choices=PROVIDER_CHOICES,
                            value=defaults.primary_model.provider.value,
                            label="Provider",
                        )
                        model_name_input = gradio.Textbox(
                            value=defaults.primary_model.model_name or "",
                            label="Model name",
                            placeholder=(
                                "Blank uses the Anthropic default; "
                                "OpenAI and Ollama need a name"
                            ),
                        )
                        use_text_input = gradio.Checkbox(
                            value=defaults.use_text_context,
                            label="Use the caption and paper text"
                        )
                        repair_input = gradio.Slider(
                            minimum=0,
                            maximum=MAX_REPAIR_ITERATIONS_IN_UI,
                            step=1,
                            value=defaults.max_repair_iterations,
                            label="Repair attempts",
                        )
                        generator_input = gradio.Dropdown(
                            choices=VERIFIER_CHOICES,
                            value=SAME_AS_TRANSCRIPTION_MODEL,
                            label="Code generation model"
                        )
                        verifier_input = gradio.Dropdown(
                            choices=VERIFIER_CHOICES,
                            value=SAME_AS_TRANSCRIPTION_MODEL,
                            label="Verifier model"
                        )
                    preset_input.change(
                        fn=self.apply_preset,
                        inputs=[preset_input],
                        outputs=[provider_input, model_name_input]
                    )
                    convert_button = gradio.Button(
                        "Convert figure",
                        variant="primary"
                    )
                with gradio.Column(scale=2):
                    # Output components are created in ResultView field order.
                    label_output = gradio.HTML()
                    with gradio.Tabs():
                        with gradio.Tab("Code"):
                            code_output = gradio.Code(
                                language="python",
                                label="Qiskit code",
                                interactive=False
                            )
                        with gradio.Tab("Transcription"):
                            circuit_image_output = gradio.Image(
                                type="pil",
                                label="Transcription, redrawn by Qiskit"
                            )
                            qasm_output = gradio.Code(
                                label="OpenQASM 3",
                                interactive=False
                            )
                        with gradio.Tab("Verification"):
                            report_output = gradio.Markdown()
                        with gradio.Tab("Repairs"):
                            repair_output = gradio.Markdown()
                        with gradio.Tab("Cost and time"):
                            usage_output = gradio.Markdown()
                        with gradio.Tab("Matrices"):
                            matrix_output = gradio.Markdown(
                                latex_delimiters=LATEX_DELIMITERS
                            )
            convert_button.click(
                fn=self.convert,
                inputs=[
                    figure_input,
                    caption_input,
                    paper_text_input,
                    provider_input,
                    model_name_input,
                    use_text_input,
                    repair_input,
                    verifier_input,
                    generator_input
                ],
                outputs=[
                    label_output,
                    qasm_output,
                    circuit_image_output,
                    code_output,
                    report_output,
                    repair_output,
                    usage_output,
                    matrix_output
                ],
            )

        return interface

    @staticmethod
    def apply_preset(preset_name: str | None) -> tuple:
        """
        Fill in the provider and model name for a quick-choice preset.

        Args:
            preset_name: The chosen preset, or None when the choice is cleared.

        Returns:
            tuple: The provider value and model name, or two no-op updates
            when cleared.
        """
        spec = MODEL_PRESETS.get(preset_name)
        if spec is None:
            return gradio.update(), gradio.update()
        return spec.provider.value, spec.model_name

    def _model_spec_for(
        self,
        provider: ModelProvider,
        model_name: str
    ) -> ModelSpec:
        """
        Build the primary model specification from the UI controls.

        A preset with its own server URL (the vLLM Qwen models) is used as is,
        so picking it from the quick-choice menu reaches the right server.
        Otherwise the configured base URL is kept only when the provider is
        unchanged, since a URL for one provider is meaningless for another.

        Args:
            provider: The selected provider.
            model_name: The model name from the text box.

        Returns:
            ModelSpec: The model specification for this request.
        """
        name = model_name.strip() or None
        preset = preset_matching(provider, name)
        if preset is not None and preset.base_url:
            # A server preset (the vLLM Qwen models) carries its own URL.
            return preset
        default_spec = self._base_settings.primary_model
        base_url = (
            default_spec.base_url
            if provider is default_spec.provider
            else None
        )
        return ModelSpec(
            provider=provider,
            model_name=model_name,
            base_url=base_url
        )


def launch_app(
    settings: PipelineSettings,
    host: str,
    port: int | None,
    share: bool,
    prices: PriceList | None = None,
) -> None:
    """
    Build and serve the web demo.

    Args:
        settings: Default pipeline settings.
        host: Interface to bind, e.g. ``"127.0.0.1"`` or ``"0.0.0.0"``.
        port: Port to bind; None lets Gradio choose.
        share: Whether to create a temporary public Gradio link.
        prices: Token prices for the cost shown with each result
    """
    matplotlib.use("Agg")

    QuScribeWebApp(settings, prices).build_interface().launch(
        server_name=host,
        server_port=port,
        share=share
    )

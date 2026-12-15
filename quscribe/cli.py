"""
Command-line interface:
``quscribe convert | matrices | synthesize | import-figures | evaluate | app``.

Exit status: 0 when the work succeeded (for ``convert``: the code was
verified), 1 when ``convert`` produced flagged code, and 2 on errors.
"""

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

import matplotlib

from quscribe.core.images import ImagePayload
from quscribe.core.matrix_trace import (
    DEFAULT_MAX_MATRIX_QUBITS,
    format_trace_markdown,
    trace_circuit,
)
from quscribe.core.models import CircuitInput, PipelineResult, TrustLabel
from quscribe.core.qasm import load_qasm
from quscribe.core.rendering import DiagramStyle
from quscribe.core.serialization import to_jsonable
from quscribe.core.usage import ModelPricing, PriceList
from quscribe.errors import InvalidInputError, QuScribeError
from quscribe.evaluation.dataset import (
    FIGURE_SET_IMAGE_VARIANTS,
    import_figure_set,
    load_manifest,
    write_manifest,
)
from quscribe.evaluation.experiment import ExperimentRunner, standard_ablations
from quscribe.evaluation.synthetic import (
    SyntheticDatasetConfig,
    SyntheticDatasetGenerator,
)
from quscribe.llm.factory import ModelProvider, ModelSpec
from quscribe.pipeline.builder import PipelineBuilder
from quscribe.pipeline.settings import PipelineSettings

logger = logging.getLogger("quscribe")

EXIT_SUCCESS = 0
EXIT_FLAGGED = 1
EXIT_ERROR = 2
PROVIDER_CHOICES = [provider.value for provider in ModelProvider]
STYLE_CHOICES = [style.value for style in DiagramStyle]
ABLATION_CHOICES = (
    "image_only",
    "image_and_text",
    "reference_free_repair",
    "oracle_repair",
    "gold_claims_repair"
)
DEFAULTS = PipelineSettings()


def main(argv: list[str] | None = None) -> int:
    """
    Parse arguments and run the chosen subcommand.

    Args:
        argv: Command-line arguments; None reads ``sys.argv``.

    Returns:
        int: The process exit status.
    """
    # The entry point chooses a headless backend; GUI backends break
    # in server threads.
    matplotlib.use("Agg")
    arguments = build_argument_parser().parse_args(argv)
    logging.basicConfig(
        level=arguments.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        return arguments.handler(arguments)
    except QuScribeError as error:
        logger.error("%s", error)
        return EXIT_ERROR


def build_argument_parser() -> argparse.ArgumentParser:
    """
    Define the command-line interface.

    Args:
        None.

    Returns:
        argparse.ArgumentParser: The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="quscribe",
        description="Verified Qiskit code from circuit figures.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    convert_parser = subparsers.add_parser(
        "convert",
        help="Convert one figure into verified Qiskit code.",
    )
    convert_parser.add_argument(
        "figure",
        type=Path,
        help="Path to the circuit figure image.",
    )
    convert_parser.add_argument(
        "--caption",
        default="",
        help="The figure caption.",
    )
    convert_parser.add_argument(
        "--paper-text-file",
        type=Path,
        help="Text file with relevant paper passages.",
    )
    convert_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("quscribe_output"),
    )
    _add_pipeline_arguments(convert_parser)
    convert_parser.set_defaults(handler=_run_convert)
    matrices_parser = subparsers.add_parser(
        "matrices",
        help="Show a circuit's gate matrices and products step by step.",
    )
    matrices_parser.add_argument(
        "qasm_file",
        type=Path,
        help="OpenQASM 3 file, e.g. circuit.qasm from convert.",
    )
    matrices_parser.add_argument(
        "--input",
        help="Input basis state, q[0] leftmost (default all zeros).",
    )
    matrices_parser.add_argument(
        "--max-matrix-qubits",
        type=int,
        default=DEFAULT_MAX_MATRIX_QUBITS,
        help="Largest register for which whole-register matrices are shown.",
    )
    matrices_parser.add_argument(
        "--output",
        type=Path,
        help="Write the Markdown here instead of printing it.",
    )
    matrices_parser.set_defaults(handler=_run_matrices)

    synthesize_parser = subparsers.add_parser(
        "synthesize",
        help="Generate the synthetic multi-style dataset.",
    )
    synthesize_parser.add_argument("--output-dir", type=Path, required=True)
    synthesize_parser.add_argument("--count", type=int, default=100)
    synthesize_parser.add_argument("--min-qubits", type=int, default=2)
    synthesize_parser.add_argument("--max-qubits", type=int, default=6)
    synthesize_parser.add_argument("--min-gates", type=int, default=3)
    synthesize_parser.add_argument("--max-gates", type=int, default=20)
    synthesize_parser.add_argument(
        "--styles",
        nargs="+",
        choices=STYLE_CHOICES,
        default=STYLE_CHOICES,
    )
    synthesize_parser.add_argument("--seed", type=int, default=0)
    synthesize_parser.set_defaults(handler=_run_synthesize)

    import_parser = subparsers.add_parser(
        "import-figures",
        help=(
            "Write manifests for a figure set "
            "(metadata/, qasm/, clean/, with_caption/)."
        ),
    )
    import_parser.add_argument(
        "source",
        type=Path,
        help="Root folder of the figure set.",
    )
    import_parser.add_argument("--output-dir", type=Path, required=True)
    import_parser.set_defaults(handler=_run_import_figures)

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Run ablations over a benchmark manifest.",
    )
    evaluate_parser.add_argument("--manifest", type=Path, required=True)
    evaluate_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("quscribe_evaluation"),
    )
    evaluate_parser.add_argument(
        "--max-items",
        type=int,
        help="Evaluate only the first N items.",
    )
    evaluate_parser.add_argument(
        "--configurations",
        nargs="+",
        choices=ABLATION_CHOICES,
        default=list(ABLATION_CHOICES),
    )
    evaluate_parser.add_argument(
        "--input-price",
        type=float,
        help="USD per million input tokens.",
    )
    evaluate_parser.add_argument(
        "--output-price",
        type=float,
        help="USD per million output tokens.",
    )
    evaluate_parser.add_argument(
        "--price",
        action="append",
        default=[],
        metavar="MODEL=INPUT,OUTPUT",
        help=(
            "Per-model USD per million tokens, repeatable, for runs that mix "
            "models; overrides --input-price/--output-price for that model."
        ),
    )
    _add_pipeline_arguments(evaluate_parser)
    evaluate_parser.set_defaults(handler=_run_evaluate)

    app_parser = subparsers.add_parser(
        "app",
        help="Launch the Gradio web demo.",
    )
    app_parser.add_argument("--host", default="127.0.0.1")
    app_parser.add_argument("--port", type=int)
    app_parser.add_argument(
        "--share",
        action="store_true",
        help="Create a temporary public link.",
    )
    app_parser.add_argument(
        "--input-price",
        type=float,
        help="USD per million input tokens, for every API model.",
    )
    app_parser.add_argument(
        "--output-price",
        type=float,
        help="USD per million output tokens, for every API model.",
    )
    app_parser.add_argument(
        "--price",
        action="append",
        default=[],
        metavar="MODEL=INPUT,OUTPUT",
        help=(
            "Price for one model, USD per million input and output tokens, "
            "e.g. claude-sonnet-5-5=2,10. Repeat for several models; "
            "overrides --input-price/--output-price for that model."
        ),
    )
    _add_pipeline_arguments(app_parser)
    app_parser.set_defaults(handler=_run_app)
    return parser


def _add_pipeline_arguments(parser: argparse.ArgumentParser) -> None:
    """
    Add the model and pipeline options shared by several subcommands.

    Args:
        parser: The subcommand parser to extend.

    Returns:
        None.
    """
    parser.add_argument(
        "--provider",
        choices=PROVIDER_CHOICES,
        default=DEFAULTS.primary_model.provider.value,
    )
    parser.add_argument(
        "--model",
        help="Model name; required for openai and ollama.",
    )
    parser.add_argument(
        "--base-url",
        help="Server URL for OpenAI-compatible providers.",
    )
    parser.add_argument(
        "--effort",
        help=(
            "Reasoning effort for the primary model (hosted models only), "
            "e.g. low, medium, high. Omit to keep the provider default."
        ),
    )
    parser.add_argument(
        "--verifier-provider",
        choices=PROVIDER_CHOICES,
        help="Separate provider for verification.",
    )
    parser.add_argument(
        "--verifier-model",
        help="Separate model for verification.",
    )
    parser.add_argument(
        "--verifier-base-url",
        help="Server URL for the verifier model.",
    )
    parser.add_argument(
        "--verifier-effort",
        help="Reasoning effort for verification.",
    )
    parser.add_argument(
        "--generator-provider",
        choices=PROVIDER_CHOICES,
        help="Separate provider for code generation."
    )
    parser.add_argument(
        "--generator-model",
        help="Separate model for code generation."
    )
    parser.add_argument(
        "--generator-base-url",
        help="Server URL for the code-generation model."
    )
    parser.add_argument(
        "--generator-effort",
        help="Reasoning effort for code generation."
    )
    parser.add_argument(
        "--repair-provider",
        choices=PROVIDER_CHOICES,
        help="Separate provider for repair."
    )
    parser.add_argument(
        "--repair-model",
        help="Separate model for repair (default: the primary model)."
    )
    parser.add_argument(
        "--repair-base-url",
        help="Server URL for the repair model."
    )
    parser.add_argument(
        "--repair-effort",
        help="Reasoning effort for repair."
    )
    parser.add_argument(
        "--max-repairs",
        type=int,
        default=DEFAULTS.max_repair_iterations,
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=DEFAULTS.max_attempts_per_call,
    )
    parser.add_argument(
        "--fidelity-threshold",
        type=float,
        default=DEFAULTS.fidelity_threshold,
    )
    parser.add_argument(
        "--code-timeout",
        type=float,
        default=DEFAULTS.code_timeout_seconds,
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=DEFAULTS.max_output_tokens,
        help=(
            "Reply token limit per model call. Raise it for hosted models "
            "on large figures (e.g. 16000); keep it low for Ollama, where "
            "it stops a runaway reply from filling the context window."
        ),
    )
    parser.add_argument(
        "--no-text-context",
        action="store_true",
        help="Ignore the caption and paper text.",
    )


def _settings_from_arguments(
    arguments: argparse.Namespace,
) -> PipelineSettings:
    """
    Build pipeline settings from parsed arguments.

    Args:
        arguments: Parsed command-line arguments.

    Returns:
        PipelineSettings: The validated settings.

    Raises:
        ConfigurationError: If a value is out of range.
    """
    primary_model = ModelSpec(
        ModelProvider(arguments.provider),
        arguments.model,
        arguments.base_url,
        arguments.effort,
    )
    return PipelineSettings(
        primary_model=primary_model,
        verifier_model=_optional_model_spec(
            arguments.verifier_provider,
            arguments.verifier_model,
            arguments.verifier_base_url,
            arguments.verifier_effort,
            primary_model,
        ),
        generator_model=_optional_model_spec(
            arguments.generator_provider,
            arguments.generator_model,
            arguments.generator_base_url,
            arguments.generator_effort,
            primary_model,
        ),
        repair_model=_optional_model_spec(
            arguments.repair_provider,
            arguments.repair_model,
            arguments.repair_base_url,
            arguments.repair_effort,
            primary_model,
        ),
        use_text_context=not arguments.no_text_context,
        max_repair_iterations=arguments.max_repairs,
        max_attempts_per_call=arguments.max_attempts,
        fidelity_threshold=arguments.fidelity_threshold,
        code_timeout_seconds=arguments.code_timeout,
        max_output_tokens=arguments.max_output_tokens,
    )


def _optional_model_spec(
    provider_value: str | None,
    model_name: str | None,
    base_url: str | None,
    effort: str | None,
    primary_model: ModelSpec,
) -> ModelSpec | None:
    """
    Build the model specification for an optional role, if any of its flags
    were given.

    Args:
        provider_value: The role's provider flag, or None.
        model_name: The role's model flag, or None.
        base_url: The role's server URL flag, or None.
        effort: The role's effort flag, or None.
        primary_model: The primary specification: its provider is used when
            only a model name is given, and the whole of it (with the role's
            effort) when only an effort is given.

    Returns:
        ModelSpec | None: The specification, or None when the role reuses the
            primary model unchanged.
    """
    if not provider_value and not model_name:
        if effort is None:
            return None
        return replace(primary_model, effort=effort)
    return ModelSpec(
        ModelProvider(provider_value or primary_model.provider.value),
        model_name,
        base_url,
        effort,
    )


def _run_convert(arguments: argparse.Namespace) -> int:
    """
    Convert one figure and write the code, transcription and full result.

    Args:
        arguments: Parsed command-line arguments.

    Returns:
        int: EXIT_SUCCESS if verified, EXIT_FLAGGED otherwise.
    """
    paper_text = (
        _read_text_file(arguments.paper_text_file)
        if arguments.paper_text_file
        else ""
    )
    circuit_input = CircuitInput(
        ImagePayload.from_file(arguments.figure),
        arguments.caption,
        paper_text,
    )
    settings = _settings_from_arguments(arguments)
    result = PipelineBuilder.from_settings(settings).build().run(circuit_input)
    _write_convert_outputs(result, arguments.output_dir)
    for role, model in settings.model_roles().items():
        print(f"{role}: {model}")
    print(
        "Trust label: abstained" if result.abstained
        else f"Trust label: {result.label.value}"
    )
    if result.error_message:
        print(f"Stopped early: {result.error_message}")
    for discrepancy in result.report.discrepancies if result.report else ():
        print(f"  - {discrepancy}")
    print(f"Outputs written to {arguments.output_dir}")
    return (
        EXIT_SUCCESS
        if result.label is TrustLabel.VERIFIED
        else EXIT_FLAGGED
    )


def _write_convert_outputs(
    result: PipelineResult,
    output_directory: Path,
) -> None:
    """
    Write the generated code, transcription and full JSON result.

    Args:
        result: The pipeline result.
        output_directory: Destination directory (created if needed).

    Returns:
        None.
    """
    output_directory.mkdir(parents=True, exist_ok=True)
    if result.generated:
        (
            output_directory / "circuit.py"
        ).write_text(result.generated.source_code, encoding="utf-8")
    if result.parsed:
        (
            output_directory / "circuit.qasm"
        ).write_text(result.parsed.qasm, encoding="utf-8")
    if result.generated:
        try:
            (output_directory / "matrices.md").write_text(
                format_trace_markdown(trace_circuit(result.generated.circuit)),
                encoding="utf-8",
            )
        except ValueError as error:  # Too many qubits to trace.
            logger.info("Matrices not written: %s", error)
    _write_json(to_jsonable(result), output_directory / "result.json")


def _run_matrices(arguments: argparse.Namespace) -> int:
    """
    Print or write the step-by-step matrices of an OpenQASM 3 circuit.

    Args:
        arguments: Parsed command-line arguments.

    Returns:
        int: EXIT_SUCCESS.

    Raises:
        InvalidInputError: If the file cannot be read or traced.
    """
    circuit = load_qasm(_read_text_file(arguments.qasm_file))
    try:
        markdown = format_trace_markdown(trace_circuit(
            circuit,
            max_matrix_qubits=arguments.max_matrix_qubits,
            initial_bitstring=arguments.input,
        ))
    except ValueError as error:
        raise InvalidInputError(str(error)) from error
    if arguments.output:
        arguments.output.write_text(markdown, encoding="utf-8")
        print(f"Matrices written to {arguments.output}")
    else:
        print(markdown)
    return EXIT_SUCCESS


def _run_synthesize(arguments: argparse.Namespace) -> int:
    """
    Generate the synthetic multi-style dataset.

    Args:
        arguments: Parsed command-line arguments.

    Returns:
        int: EXIT_SUCCESS.
    """
    config = SyntheticDatasetConfig(
        circuit_count=arguments.count,
        min_qubits=arguments.min_qubits,
        max_qubits=arguments.max_qubits,
        min_gates=arguments.min_gates,
        max_gates=arguments.max_gates,
        styles=tuple(DiagramStyle(style) for style in arguments.styles),
        seed=arguments.seed,
    )
    items = SyntheticDatasetGenerator(config).generate(arguments.output_dir)
    print(f"Wrote {len(items)} circuits to {arguments.output_dir}")
    return EXIT_SUCCESS


def _run_import_figures(arguments: argparse.Namespace) -> int:
    """
    Write ``manifest_clean.jsonl`` and ``manifest_with_caption.jsonl`` for a
    figure set.

    Args:
        arguments: Parsed command-line arguments.

    Returns:
        int: EXIT_SUCCESS.
    """
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    for image_variant in FIGURE_SET_IMAGE_VARIANTS:
        items = import_figure_set(arguments.source, image_variant)
        manifest_path = (
            arguments.output_dir / f"manifest_{image_variant}.jsonl"
        )
        write_manifest(items, manifest_path)
        print(f"Wrote {len(items)} figures to {manifest_path}")

    return EXIT_SUCCESS


def _run_evaluate(arguments: argparse.Namespace) -> int:
    """
    Run the selected ablations and write JSON and markdown reports.

    Args:
        arguments: Parsed command-line arguments.

    Returns:
        int: EXIT_SUCCESS.

    Raises:
        InvalidInputError: If only one of the two prices is given.
    """
    settings = _settings_from_arguments(arguments)
    items = load_manifest(arguments.manifest)[: arguments.max_items]
    selected_names = set(arguments.configurations)
    configurations = [
        configuration
        for configuration in standard_ablations(settings.max_repair_iterations)
        if configuration.name in selected_names
    ]
    report = ExperimentRunner(
        settings,
        _price_list_from_arguments(arguments),
    ).run(items, configurations)
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        to_jsonable(report),
        arguments.output_dir / "evaluation_report.json"
    )
    markdown_report = report.to_markdown()
    (arguments.output_dir / "evaluation_report.md").write_text(
        markdown_report,
        encoding="utf-8",
    )
    print(markdown_report)
    return EXIT_SUCCESS


def _run_app(arguments: argparse.Namespace) -> int:
    """
    Launch the Gradio web demo (blocks until stopped).

    Gradio is imported here so the other subcommands start without loading it.

    Args:
        arguments: Parsed command-line arguments.

    Returns:
        int: EXIT_SUCCESS once the server stops.
    """
    from quscribe.app.gradio_app import launch_app

    launch_app(
        _settings_from_arguments(arguments),
        arguments.host,
        arguments.port,
        arguments.share,
        _price_list_from_arguments(arguments),
    )
    return EXIT_SUCCESS


def _pricing_from_arguments(
    arguments: argparse.Namespace,
) -> ModelPricing | None:
    """
    Build token pricing when both prices are supplied.

    Args:
        arguments: Parsed command-line arguments.

    Returns:
        ModelPricing | None: The pricing, or None when neither price is given.

    Raises:
        InvalidInputError: If only one of the two prices is given.
    """
    prices = (arguments.input_price, arguments.output_price)
    if all(price is None for price in prices):
        return None
    if any(price is None for price in prices):
        raise InvalidInputError(
            "Give both --input-price and --output-price, or neither."
        )
    return ModelPricing(arguments.input_price, arguments.output_price)


def _price_list_from_arguments(
    arguments: argparse.Namespace,
) -> PriceList | None:
    """
    Build per-model prices from --input-price/--output-price and --price.

    Args:
        arguments: Parsed command-line arguments.

    Returns:
        PriceList | None: The prices, or None when none were given.

    Raises:
        InvalidInputError: If a --price value is malformed.
    """
    per_model = {}
    for value in arguments.price:
        model_name, separator, numbers = value.partition("=")
        parts = numbers.split(",")
        try:
            if not separator or not model_name.strip() or len(parts) != 2:
                raise ValueError
            per_model[model_name.strip()] = ModelPricing(
                float(parts[0]), float(parts[1])
            )
        except ValueError as error:
            raise InvalidInputError(
                f"--price {value!r}: use MODEL=INPUT,OUTPUT, "
                "e.g. claude-sonnet-5-5=2,10."
            ) from error
    default = _pricing_from_arguments(arguments)
    if default is None and not per_model:
        return None
    return PriceList(default, per_model)


def _read_text_file(text_path: Path) -> str:
    """
    Read a UTF-8 text file.

    Args:
        text_path: The file to read.

    Returns:
        str: The file contents.

    Raises:
        InvalidInputError: If the file cannot be read.
    """
    try:
        return text_path.read_text(encoding="utf-8")
    except OSError as error:
        raise InvalidInputError(f"Cannot read {text_path}: {error}") from error


def _write_json(payload: object, output_path: Path) -> None:
    """
    Write a JSON-compatible payload with indentation.

    Args:
        payload: The data to write.
        output_path: Destination file.

    Returns:
        None.
    """
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

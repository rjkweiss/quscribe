"""
Check how well a model (with or without a LoRA adapter) transcribes figures.

This is the Diagram Parser's step on its own: one call per figure, with the
parser's real prompt, scored against the reference. It needs no API key and
no server, so it is the quick way to compare training snapshots. The full
pipeline (verifier, repair) is still measured with ``quscribe evaluate``.

Inputs can be the synthetic ``validation.jsonl`` from make_training_data.py
or a QuScribe ``manifest.jsonl`` (e.g. the real core subset).

Each figure gets one outcome:

* correct: same unitary (fidelity >= threshold) and same measurements;
* wrong: a valid program for a different circuit;
* invalid: no program could be read from the reply;
* abstained: the reply was ``UNDERSPECIFIED: ...``.

The model is either loaded here with MLX (on a Mac), or reached through an
OpenAI-compatible server with ``--base-url`` (vLLM on a GPU, mlx_vlm.server,
Ollama); with a server, ``--workers`` sends several figures at once.

Usage:
    # GPU: a vLLM server already running on port 8000
    python tools/finetune/quick_eval.py --base-url http://localhost:8000/v1 \\
        --model qwen-lora --workers 8 \\
        --input data/finetune/validation.jsonl manifests/real.jsonl \\
        --output results/quick_eval/qwen9b_lora.json

    # Mac: MLX in-process
    python tools/finetune/quick_eval.py --model models/qwen3.5-4b-4bit \\
        --adapter runs/qwen4b_lora/snapshots/iter_00400 \\
        --input data/finetune/validation.jsonl data/real/manifest_core.jsonl \\
        --output results/quick_eval/iter_00400.json
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from quscribe.components.figure_context import build_figure_message
from quscribe.components.parser import (
    PARSER_SYSTEM_PROMPT,
    PRIMARY_READING_INSTRUCTION,
)
from quscribe.core.circuit_analysis import measurement_map, unitary_fidelity
from quscribe.core.qasm import load_qasm, parse_qasm_response
from quscribe.errors import (
    CircuitAnalysisError,
    QuScribeError,
    UnderspecifiedCircuitError,
)
from quscribe.evaluation.dataset import load_manifest

DEFAULT_FIDELITY_THRESHOLD = 0.99
# (system prompt, user text, image path) -> reply text
GenerateFunction = Callable[[str, str, Path], str]


@dataclass(frozen=True)
class EvalCase:
    """
    One figure to transcribe.

    Attributes:
        case_id: Identifier.
        image_path: The figure.
        user_text: The parser's user message text.
        reference_qasm: The expected program, or "" when the right answer is
            to abstain.
        expects_abstention: Whether the right answer is UNDERSPECIFIED.
        source: Which input file the case came from.
    """

    case_id: str
    image_path: Path
    user_text: str
    reference_qasm: str
    expects_abstention: bool
    source: str


@dataclass(frozen=True)
class EvalOutcome:
    """
    The scored reply for one case.

    Attributes:
        case_id: Identifier.
        source: Which input file the case came from.
        outcome: correct, wrong, invalid or abstained.
        expects_abstention: Whether abstaining was the right answer.
        fidelity: Unitary fidelity with the reference (0.0 if none).
        measurements_match: Whether the measurement maps match.
        qasm_fixes: Syntax fixes the normalizer needed.
        detail: The parse error or abstention reason, if any.
        seconds: Generation time.
        reply: The model's reply.
    """

    case_id: str
    source: str
    outcome: str
    expects_abstention: bool
    fidelity: float
    measurements_match: bool
    qasm_fixes: tuple[str, ...]
    detail: str
    seconds: float
    reply: str


def cases_from_training_rows(path: Path) -> list[EvalCase]:
    """
    Read cases from a make_training_data.py JSONL file.

    Args:
        path: The JSONL file (e.g. validation.jsonl).

    Returns:
        list[EvalCase]: One case per row.
    """
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        answer = row["messages"][2]["content"]
        expects_abstention = answer.lstrip().startswith("UNDERSPECIFIED")
        cases.append(EvalCase(
            case_id=row["id"],
            image_path=path.parent / row["images"][0],
            user_text=row["messages"][1]["content"],
            reference_qasm=(
                "" if expects_abstention
                else parse_qasm_response(answer).qasm
            ),
            expects_abstention=expects_abstention,
            source=path.name,
        ))
    return cases


def cases_from_manifest(path: Path, include_text: bool) -> list[EvalCase]:
    """
    Read cases from a QuScribe manifest.

    Args:
        path: The manifest file.
        include_text: Whether to give the model the caption and paper text.

    Returns:
        list[EvalCase]: One case per item. Without text, items marked
            requires_text expect an abstention.
    """
    cases = []
    for item in load_manifest(path):
        message = build_figure_message(
            item.to_circuit_input(), include_text, PRIMARY_READING_INSTRUCTION
        )
        cases.append(EvalCase(
            case_id=item.item_id,
            image_path=item.image_path,
            user_text=message.text,
            reference_qasm=item.reference_qasm,
            expects_abstention=item.requires_text and not include_text,
            source=path.name,
        ))
    return cases


def load_cases(path: Path, include_text: bool) -> list[EvalCase]:
    """
    Read cases from either kind of file.

    Args:
        path: A training JSONL file or a QuScribe manifest.
        include_text: Whether manifest items get their text context.

    Returns:
        list[EvalCase]: The cases.
    """
    first_line = path.read_text(encoding="utf-8").split("\n", 1)[0]
    if "messages" in json.loads(first_line):
        return cases_from_training_rows(path)
    return cases_from_manifest(path, include_text)


def score_reply(
    case: EvalCase,
    reply: str,
    seconds: float,
    fidelity_threshold: float = DEFAULT_FIDELITY_THRESHOLD,
) -> EvalOutcome:
    """
    Score one reply against the case's reference.

    Args:
        case: The case.
        reply: The model's reply.
        seconds: Generation time.
        fidelity_threshold: Minimum fidelity to count as the same circuit.

    Returns:
        EvalOutcome: The outcome.
    """
    outcome = {
        "case_id": case.case_id,
        "source": case.source,
        "expects_abstention": case.expects_abstention,
        "fidelity": 0.0,
        "measurements_match": False,
        "qasm_fixes": (),
        "detail": "",
        "seconds": round(seconds, 2),
        "reply": reply,
    }
    try:
        parsed = parse_qasm_response(reply)
    except UnderspecifiedCircuitError as error:
        return EvalOutcome(outcome="abstained", **outcome | {
            "detail": str(error)
        })
    except QuScribeError as error:
        return EvalOutcome(outcome="invalid", **outcome | {
            "detail": str(error)
        })

    outcome["qasm_fixes"] = tuple(parsed.qasm_fixes)
    if case.expects_abstention:
        return EvalOutcome(outcome="wrong", **outcome | {
            "detail": "answered a figure that needs its text"
        })
    reference = load_qasm(case.reference_qasm)
    try:
        fidelity = unitary_fidelity(parsed.circuit, reference)
    except CircuitAnalysisError as error:
        return EvalOutcome(outcome="wrong", **outcome | {
            "detail": str(error)
        })
    measurements_match = (
        measurement_map(parsed.circuit) == measurement_map(reference)
    )
    is_correct = fidelity >= fidelity_threshold and measurements_match
    return EvalOutcome(
        outcome="correct" if is_correct else "wrong",
        **outcome | {
            "fidelity": round(fidelity, 4),
            "measurements_match": measurements_match,
        },
    )


def summarize(outcomes: list[EvalOutcome]) -> dict:
    """
    Count outcomes per input file.

    Args:
        outcomes: All scored replies.

    Returns:
        dict: Per source: cases, the count of each outcome, accuracy
            (correct answers plus right abstentions), and how many replies
            needed syntax fixes.
    """
    summary = {}
    for source in dict.fromkeys(outcome.source for outcome in outcomes):
        group = [outcome for outcome in outcomes if outcome.source == source]
        counts = Counter(outcome.outcome for outcome in group)
        right_abstentions = sum(
            outcome.outcome == "abstained" and outcome.expects_abstention
            for outcome in group
        )
        summary[source] = {
            "cases": len(group),
            **{name: counts.get(name, 0)
               for name in ("correct", "wrong", "invalid", "abstained")},
            "right_abstentions": right_abstentions,
            "accuracy": round(
                (counts.get("correct", 0) + right_abstentions) / len(group), 3
            ),
            "needed_fixes": sum(bool(o.qasm_fixes) for o in group),
            "mean_seconds": round(
                sum(o.seconds for o in group) / len(group), 1
            ),
        }
    return summary


def summary_table(summary: dict) -> str:
    """
    Format the summary as a markdown table.

    Args:
        summary: The output of ``summarize``.

    Returns:
        str: The table.
    """
    columns = ("cases", "correct", "wrong", "invalid", "abstained",
               "right_abstentions", "accuracy", "needed_fixes", "mean_seconds")
    lines = [
        "| input | " + " | ".join(columns) + " |",
        "|---" * (len(columns) + 1) + "|",
    ]
    for source, row in summary.items():
        cells = " | ".join(str(row[column]) for column in columns)
        lines.append(f"| {source} | {cells} |")
    return "\n".join(lines)


def evaluate(
    cases: list[EvalCase],
    generate: GenerateFunction,
    fidelity_threshold: float = DEFAULT_FIDELITY_THRESHOLD,
    workers: int = 1,
) -> list[EvalOutcome]:
    """
    Transcribe and score every case.

    Args:
        cases: The cases.
        generate: Calls the model.
        fidelity_threshold: Minimum fidelity to count as the same circuit.
        workers: Cases sent at once (only useful with a server).

    Returns:
        list[EvalOutcome]: The outcomes, in case order.
    """
    def run(numbered: tuple[int, EvalCase]) -> EvalOutcome:
        number, case = numbered
        started = time.perf_counter()
        reply = generate(PARSER_SYSTEM_PROMPT, case.user_text, case.image_path)
        outcome = score_reply(
            case, reply, time.perf_counter() - started, fidelity_threshold
        )
        print(f"[{number}/{len(cases)}] {case.case_id}: {outcome.outcome}"
              f" ({outcome.seconds:.0f}s)", flush=True)
        return outcome

    numbered = list(enumerate(cases, start=1))
    if workers <= 1:
        return [run(item) for item in numbered]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run, numbered))


def server_generator(
    base_url: str, model_name: str, max_tokens: int
) -> GenerateFunction:
    """
    Return a function that calls an OpenAI-compatible server.

    The request has the pipeline's shape (system text, then the user's text
    and the figure), thinking is turned off the way the pipeline does it
    (``reasoning_effort: "none"``, which vLLM, Ollama and mlx_vlm.server
    accept), and decoding is greedy.

    Args:
        base_url: The server's /v1 URL.
        model_name: The served model name.
        max_tokens: Reply length limit.

    Returns:
        GenerateFunction: The caller.
    """
    import openai

    client = openai.OpenAI(
        base_url=base_url, api_key="local", timeout=3600.0, max_retries=0
    )

    def call(system: str, user: str, image_path: Path) -> str:
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        suffix = image_path.suffix.lower().lstrip(".") or "png"
        media = "jpeg" if suffix in ("jpg", "jpeg") else suffix
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": [
                    {"type": "text", "text": user},
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/{media};base64,{encoded}"}},
                ]},
            ],
            max_tokens=max_tokens,
            temperature=0.0,
            extra_body={"reasoning_effort": "none"},
        )
        return response.choices[0].message.content or ""

    return call


def mlx_generator(
    model_path: str, adapter_path: str | None, max_tokens: int
) -> GenerateFunction:
    """
    Load an MLX model (and adapter) and return a function that calls it.

    Args:
        model_path: The MLX model folder.
        adapter_path: A folder with adapters.safetensors, or None.
        max_tokens: Reply length limit.

    Returns:
        GenerateFunction: Greedy generation with thinking off.
    """
    from mlx_vlm import apply_chat_template, generate, load
    from mlx_vlm.utils import load_config

    model, processor = load(model_path, adapter_path=adapter_path)
    config = load_config(model_path)

    def call(system: str, user: str, image_path: Path) -> str:
        prompt = apply_chat_template(
            processor,
            config,
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            num_images=1,
            enable_thinking=False,
        )
        result = generate(
            model,
            processor,
            prompt,
            image=[str(image_path)],
            max_tokens=max_tokens,
            temperature=0.0,
        )
        return result.text

    return call


def parse_arguments() -> argparse.Namespace:
    """
    Read the command-line options.

    Returns:
        argparse.Namespace: The options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--model", required=True,
                        help="MLX model folder, or the served model name "
                        "with --base-url")
    parser.add_argument("--adapter",
                        help="MLX adapter folder (omit for the base model)")
    parser.add_argument("--base-url",
                        help="OpenAI-compatible server, e.g. "
                        "http://localhost:8000/v1 (skips MLX)")
    parser.add_argument("--workers", type=int, default=1,
                        help="figures sent at once to a server")
    parser.add_argument("--input", type=Path, nargs="+", required=True,
                        help="validation.jsonl and/or manifest files")
    parser.add_argument("--with-text", action="store_true",
                        help="give manifest items their caption and text")
    parser.add_argument("--limit", type=int,
                        help="at most this many cases per input")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--fidelity-threshold", type=float,
                        default=DEFAULT_FIDELITY_THRESHOLD)
    parser.add_argument("--output", type=Path, required=True,
                        help="JSON file for the outcomes and summary")
    return parser.parse_args()


def main() -> None:
    """
    Run the evaluation and write the results.
    """
    arguments = parse_arguments()
    cases = []
    for path in arguments.input:
        cases += load_cases(path, arguments.with_text)[: arguments.limit]
    if arguments.base_url:
        generate = server_generator(
            arguments.base_url, arguments.model, arguments.max_tokens
        )
    else:
        generate = mlx_generator(
            arguments.model, arguments.adapter, arguments.max_tokens
        )
    outcomes = evaluate(
        cases, generate, arguments.fidelity_threshold, arguments.workers
    )
    summary = summarize(outcomes)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps({
        "model": arguments.model,
        "adapter": arguments.adapter,
        "base_url": arguments.base_url,
        "with_text": arguments.with_text,
        "summary": summary,
        "outcomes": [asdict(outcome) for outcome in outcomes],
    }, indent=2) + "\n", encoding="utf-8")
    print(summary_table(summary))
    print(f"Wrote {arguments.output}")


if __name__ == "__main__":
    main()

"""
Generate synthetic training data for fine-tuning the Diagram Parser.

Each example is a random circuit drawn in one of QuScribe's drawing styles,
paired with the exact OpenQASM 3 program the parser should return for it.
The prompt is the parser's own system prompt and reading instruction, so the
fine-tuned model learns the pipeline's real task and format.

There are three kinds of example:

* circuit: a plain random circuit (some with a caption that adds nothing);
* defined_box: a labelled box whose contents only the caption gives, so the
  model learns to declare it as a ``gate`` from the text;
* opaque_box: a labelled box nothing defines, whose answer is
  ``UNDERSPECIFIED: ...``, so fine-tuning does not unlearn abstention.

Nothing here comes from the benchmark: circuits are random, and any circuit
equivalent to a benchmark reference is dropped (see ``--exclude``).

Output (the layout ``mlx_vlm.train --data`` reads)::

    <output>/train.jsonl        training rows
    <output>/validation.jsonl   held-out rows
    <output>/images/*.png       the figures
    <output>/summary.json       counts by style, width, size and kind

Usage:
    python tools/finetune/make_training_data.py --output data/finetune \\
        --count 2000 --exclude data/real data/dev data/handdrawn
"""

from __future__ import annotations

import argparse
import io
import json
import random
from collections import Counter
from fractions import Fraction
from math import pi
from pathlib import Path

from PIL import Image, ImageFilter
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import (
    CHGate,
    CRXGate,
    CRYGate,
    CSwapGate,
    CYGate,
    PhaseGate,
    SXGate,
)
from qiskit.converters import circuit_to_dag

from quscribe.components.figure_context import build_figure_message
from quscribe.components.parser import (
    INDEPENDENT_READING_INSTRUCTION,
    PARSER_SYSTEM_PROMPT,
    PRIMARY_READING_INSTRUCTION,
)
from quscribe.core.circuit_analysis import unitary_fidelity
from quscribe.core.conventions import UNDERSPECIFIED_MARKER
from quscribe.core.images import ImagePayload
from quscribe.core.models import CircuitInput
from quscribe.core.qasm import load_qasm
from quscribe.core.rendering import (
    STANDARD_GATE_NAMES,
    DiagramStyle,
    render_circuit,
)
from quscribe.evaluation.synthetic import (
    STANDARD_GATE_TEMPLATES,
    GateTemplate,
    RandomCircuitGenerator,
)

# The generator's catalogue plus the other stdgates.inc gates the prompt
# allows, so the model sees every gate it may be asked to write.
TRAINING_GATE_TEMPLATES = (
    *STANDARD_GATE_TEMPLATES,
    GateTemplate(SXGate, 1),
    GateTemplate(PhaseGate, 1, 1),
    GateTemplate(CYGate, 2),
    GateTemplate(CHGate, 2),
    GateTemplate(CRXGate, 2, 1),
    GateTemplate(CRYGate, 2, 1),
    GateTemplate(CSwapGate, 3),
)
# Box labels. "U" is left out because it is a built-in OpenQASM 3 gate.
BOX_LABELS = ("U_f", "Oracle", "V", "W", "G", "B", "U_1", "Q")
WIRE_NAMES = "abc"
BLAND_CAPTIONS = (
    "Quantum circuit for the protocol described in the text.",
    "The {n}-qubit circuit used in our experiment.",
    "Circuit diagram. Time runs from left to right.",
)
DEFINITION_CAPTIONS = (
    (
        "The box labelled {label} acts on {k} wire(s); calling them a, b, c "
        "from top to bottom, {label} applies {body}."
    ),
    (
        "Here {label} denotes the subroutine {body} on its wires a, b, c "
        "(top to bottom)."
    ),
)
MAX_ANGLE_DENOMINATOR = 16
EQUIVALENCE_FIDELITY = 0.99
QASM_HEADER = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'


def angle_text(angle: float) -> str:
    """
    Write an angle as a multiple of pi, the way the prompt asks for.

    Args:
        angle: The angle in radians.

    Returns:
        str: E.g. ``pi/4``, ``-pi/2``, ``3*pi/4`` or ``pi``.
    """
    ratio = Fraction(angle / pi).limit_denominator(MAX_ANGLE_DENOMINATOR)
    sign = "-" if ratio < 0 else ""
    numerator, denominator = abs(ratio.numerator), ratio.denominator
    if numerator == 0:
        return "0"
    multiple = "pi" if numerator == 1 else f"{numerator}*pi"
    return f"{sign}{multiple}" if denominator == 1 else (
        f"{sign}{multiple}/{denominator}"
    )


def gate_call(name: str, params, operands: list[str]) -> str:
    """
    Write one gate application, e.g. ``crz(pi/4) q[0], q[2];``.

    Args:
        name: The gate name.
        params: The gate's angles.
        operands: The qubit operands as text.

    Returns:
        str: The statement.
    """
    angles = ", ".join(angle_text(float(p)) for p in params)
    head = f"{name}({angles})" if angles else name
    return f"{head} {', '.join(operands)};"


def gate_body(definition: QuantumCircuit) -> str:
    """
    Write a labelled box's contents on wires named a, b, c.

    Args:
        definition: The box's circuit.

    Returns:
        str: The statements, e.g. ``cx a, b; h b;``.
    """
    return " ".join(
        gate_call(
            instruction.operation.name,
            instruction.operation.params,
            [
                WIRE_NAMES[definition.find_bit(qubit).index]
                for qubit in instruction.qubits
            ],
        )
        for instruction in definition.data
    )


def gate_declarations(circuit: QuantumCircuit) -> list[str]:
    """
    Declare each labelled box the circuit uses, once, as a ``gate``.

    Args:
        circuit: The circuit.

    Returns:
        list[str]: One declaration per box label, in order of first use.
    """
    declared = {}
    for instruction in circuit.data:
        operation = instruction.operation
        if operation.definition is None or operation.name in declared:
            continue
        if operation.name in STANDARD_GATE_NAMES:
            continue
        wires = ", ".join(WIRE_NAMES[: operation.num_qubits])
        body = gate_body(operation.definition)
        declared[operation.name] = (
            f"gate {operation.name} {wires} {{ {body} }}"
        )
    return list(declared.values())


def canonical_qasm(circuit: QuantumCircuit) -> str:
    """
    Write a circuit in the parser's target format.

    Gates are listed in time order, one layer of the drawing at a time and
    top to bottom within a layer, matching the reading instruction.
    Labelled boxes are declared as gates first, as the prompt asks.
    Measurements come last (the generator only adds final measurements).

    Args:
        circuit: A circuit of stdgates.inc gates, labelled boxes and
            measurements.

    Returns:
        str: The OpenQASM 3 program.
    """
    lines = [QASM_HEADER.rstrip("\n"), *gate_declarations(circuit)]
    lines.append(f"qubit[{circuit.num_qubits}] q;")
    if circuit.num_clbits:
        lines.append(f"bit[{circuit.num_clbits}] c;")
    measurements = {}
    for layer in circuit_to_dag(circuit).layers():
        operations = sorted(
            layer["graph"].op_nodes(),
            key=lambda node: min(
                circuit.find_bit(qubit).index for qubit in node.qargs
            ),
        )
        for node in operations:
            qubits = [circuit.find_bit(qubit).index for qubit in node.qargs]
            if node.name == "measure":
                clbit = circuit.find_bit(node.cargs[0]).index
                measurements[clbit] = f"c[{clbit}] = measure q[{qubits[0]}];"
                continue
            operands = [f"q[{index}]" for index in qubits]
            lines.append(gate_call(node.name, node.op.params, operands))
    lines.extend(measurements[clbit] for clbit in sorted(measurements))
    return "\n".join(lines) + "\n"


def add_measurements(circuit: QuantumCircuit, rng: random.Random) -> None:
    """
    Measure all qubits, or a random subset, into a register named c.

    Args:
        circuit: The circuit, changed in place.
        rng: The random source.
    """
    qubits = list(range(circuit.num_qubits))
    if rng.random() >= 0.6:
        qubits = sorted(rng.sample(qubits, rng.randint(1, len(qubits))))
    circuit.add_register(ClassicalRegister(len(qubits), "c"))
    for clbit, qubit in enumerate(qubits):
        circuit.measure(qubit, clbit)


def insert_box(
    circuit: QuantumCircuit, rng: random.Random, defined: bool
) -> tuple[QuantumCircuit, str, QuantumCircuit | None]:
    """
    Insert a labelled box drawn as a solid block.

    Args:
        circuit: The random circuit.
        rng: The random source.
        defined: Whether the box has contents (to be given in the caption)
            or is opaque (no definition anywhere).

    Returns:
        tuple: The circuit with the box, the box's label, and the box's
            contents (None when opaque).
    """
    label = rng.choice(BOX_LABELS)
    width = rng.randint(1, min(3, circuit.num_qubits))
    targets = sorted(rng.sample(range(circuit.num_qubits), width))
    contents = None
    if defined:
        templates = [
            template
            for template in TRAINING_GATE_TEMPLATES
            if template.qubit_count <= width
        ]
        contents = RandomCircuitGenerator(rng, templates).generate(
            width, rng.randint(1, 3), add_measurements=False
        )
        contents.name = label
        box = contents.to_gate()
    else:
        box = Gate(label, width, [])
    position = rng.randint(0, len(circuit.data))
    boxed = circuit.copy_empty_like()
    for index, instruction in enumerate(circuit.data):
        if index == position:
            boxed.append(box, targets)
        boxed.append(instruction)
    if position == len(circuit.data):
        boxed.append(box, targets)
    return boxed, label, contents


def scanned(image: Image.Image, rng: random.Random) -> Image.Image:
    """
    Make a figure look photocopied or scanned: slight tilt, blur and grain.

    Args:
        image: The clean figure.
        rng: The random source.

    Returns:
        Image.Image: The degraded figure.
    """
    gray = image.convert("L").rotate(
        rng.uniform(-1.2, 1.2), expand=True, fillcolor=255
    )
    gray = gray.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
    noise = Image.effect_noise(gray.size, rng.uniform(4, 12))
    gray = Image.blend(gray, noise, 0.08)
    buffer = io.BytesIO()
    gray.convert("RGB").save(buffer, "JPEG", quality=rng.randint(45, 80))
    return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")


def shrink(image: Image.Image, max_side: int) -> Image.Image:
    """
    Downscale an image so its longer side is at most ``max_side`` pixels.

    Args:
        image: The image.
        max_side: The size limit.

    Returns:
        Image.Image: The image, unchanged if it already fits.
    """
    scale = max_side / max(image.size)
    if scale >= 1:
        return image
    new_size = (round(image.width * scale), round(image.height * scale))
    return image.resize(new_size, Image.LANCZOS)


def load_excluded_references(folders: list[Path]) -> dict[int, list]:
    """
    Load benchmark references so equivalent random circuits can be dropped.

    Args:
        folders: Figure-set folders, each with a ``qasm/`` subfolder.

    Returns:
        dict[int, list]: Reference circuits (measurements removed) by width.
    """
    by_width: dict[int, list] = {}
    for folder in folders:
        for path in sorted((folder / "qasm").glob("*.qasm")):
            text = path.read_text(encoding="utf-8")
            if "PHI" in text:
                continue
            circuit = load_qasm(text).remove_final_measurements(inplace=False)
            by_width.setdefault(circuit.num_qubits, []).append(circuit)
    return by_width


def matches_a_reference(
    circuit: QuantumCircuit, references: dict[int, list]
) -> bool:
    """
    Tell whether a circuit is equivalent to a benchmark reference.

    Args:
        circuit: The candidate training circuit.
        references: Reference circuits by width.

    Returns:
        bool: True if any same-width reference has the same unitary.
    """
    bare = circuit.remove_final_measurements(inplace=False)
    return any(
        unitary_fidelity(bare, reference) >= EQUIVALENCE_FIDELITY
        for reference in references.get(bare.num_qubits, ())
    )


def user_prompt(instruction: str, figure: ImagePayload, caption: str) -> str:
    """
    Build the user text exactly as the parser sends it.

    Args:
        instruction: The reading instruction.
        figure: The figure (needed to build the message; not in the text).
        caption: The figure caption, or "" for an image-only example.

    Returns:
        str: The user message text.
    """
    message = build_figure_message(
        CircuitInput(figure=figure, caption=caption), True, instruction
    )
    return message.text


def make_example(
    index: int,
    rng: random.Random,
    arguments: argparse.Namespace,
    references: dict[int, list],
    images_folder: Path,
) -> tuple[dict, dict] | None:
    """
    Build one training row and its summary entry.

    Args:
        index: Example number, used in the id and file name.
        rng: The random source.
        arguments: The command-line options.
        references: Benchmark references to avoid.
        images_folder: Where to save the figure.

    Returns:
        tuple[dict, dict] | None: The row and its summary, or None if the
            circuit matched a benchmark reference.
    """
    qubit_count = rng.randint(arguments.min_qubits, arguments.max_qubits)
    gate_count = rng.randint(arguments.min_gates, arguments.max_gates)
    circuit = RandomCircuitGenerator(rng, TRAINING_GATE_TEMPLATES).generate(
        qubit_count, gate_count, add_measurements=False
    )
    if matches_a_reference(circuit, references):
        return None

    kind, caption = "circuit", ""
    draw = rng.random()
    if draw < arguments.opaque_box_fraction:
        circuit, label, _ = insert_box(circuit, rng, defined=False)
        kind = "opaque_box"
        answer = (
            f"{UNDERSPECIFIED_MARKER} the box labelled {label} is a solid "
            f"block with no gates drawn inside, and no caption or text "
            f"defines it."
        )
    else:
        if draw < arguments.opaque_box_fraction + arguments.box_fraction:
            circuit, label, contents = insert_box(circuit, rng, defined=True)
            kind = "defined_box"
            caption = rng.choice(DEFINITION_CAPTIONS).format(
                label=label,
                k=contents.num_qubits,
                body=gate_body(contents).rstrip(";"),
            )
        elif rng.random() < arguments.caption_fraction:
            caption = rng.choice(BLAND_CAPTIONS).format(n=qubit_count)
        if rng.random() < arguments.measurement_probability:
            add_measurements(circuit, rng)
        answer = f"```qasm\n{canonical_qasm(circuit)}```"

    style = rng.choice(list(DiagramStyle))
    figure = Image.open(io.BytesIO(render_circuit(circuit, style).png_bytes))
    figure = shrink(figure.convert("RGB"), arguments.max_image_side)
    is_scan = rng.random() < arguments.scan_fraction
    if is_scan:
        figure = scanned(figure, rng)
    image_name = f"syn_{index:05d}.png"
    figure.save(images_folder / image_name)

    instruction = (
        INDEPENDENT_READING_INSTRUCTION
        if rng.random() < arguments.independent_fraction
        else PRIMARY_READING_INSTRUCTION
    )
    payload = ImagePayload.from_pil_image(figure)
    row = {
        "id": f"syn_{index:05d}",
        "images": [f"images/{image_name}"],
        "messages": [
            {"role": "system", "content": PARSER_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt(
                instruction, payload, caption
            )},
            {"role": "assistant", "content": answer},
        ],
    }
    summary = {
        "style": style.value + ("+scan" if is_scan else ""),
        "qubits": qubit_count,
        "gates": gate_count,
        "kind": kind,
        "captioned": bool(caption),
        "measured": circuit.num_clbits > 0,
    }
    return row, summary


def write_jsonl(rows: list[dict], path: Path) -> None:
    """
    Write rows as JSON lines.

    Args:
        rows: The rows.
        path: The destination file.
    """
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_arguments() -> argparse.Namespace:
    """
    Read the command-line options.

    Returns:
        argparse.Namespace: The options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--output", type=Path, default=Path("data/finetune"))
    parser.add_argument("--count", type=int, default=2000,
                        help="examples to generate (train + validation)")
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=6180)
    parser.add_argument("--min-qubits", type=int, default=2)
    parser.add_argument("--max-qubits", type=int, default=6)
    parser.add_argument("--min-gates", type=int, default=3)
    parser.add_argument("--max-gates", type=int, default=16)
    parser.add_argument("--measurement-probability", type=float, default=0.4)
    parser.add_argument("--opaque-box-fraction", type=float, default=0.05,
                        help="examples whose answer is UNDERSPECIFIED")
    parser.add_argument("--box-fraction", type=float, default=0.08,
                        help="examples with a labelled box the caption "
                        "defines")
    parser.add_argument("--caption-fraction", type=float, default=0.1,
                        help="plain examples given a caption that adds "
                        "nothing")
    parser.add_argument("--scan-fraction", type=float, default=0.25)
    parser.add_argument("--independent-fraction", type=float, default=0.3,
                        help="examples using the verifier's reading prompt")
    parser.add_argument("--max-image-side", type=int, default=768)
    parser.add_argument("--exclude", type=Path, nargs="*", default=[],
                        help="figure-set folders whose circuits to avoid")
    return parser.parse_args()


def main() -> None:
    """
    Generate the dataset and print a short summary.
    """
    arguments = parse_arguments()
    images_folder = arguments.output / "images"
    images_folder.mkdir(parents=True, exist_ok=True)
    references = load_excluded_references(arguments.exclude)
    rng = random.Random(arguments.seed)

    rows, summaries, excluded, index = [], [], 0, 0
    while len(rows) < arguments.count:
        example = make_example(
            index, rng, arguments, references, images_folder
        )
        index += 1
        if example is None:
            excluded += 1
            continue
        rows.append(example[0])
        summaries.append(example[1])
        if len(rows) % 100 == 0:
            print(f"{len(rows)}/{arguments.count} examples")

    validation_size = max(1, round(len(rows) * arguments.validation_fraction))
    write_jsonl(rows[validation_size:], arguments.output / "train.jsonl")
    write_jsonl(rows[:validation_size], arguments.output / "validation.jsonl")

    summary = {
        "examples": len(rows),
        "train": len(rows) - validation_size,
        "validation": validation_size,
        "excluded_as_benchmark_equivalent": excluded,
        "reference_circuits_checked": sum(map(len, references.values())),
        "by_style": Counter(s["style"] for s in summaries),
        "by_qubits": Counter(s["qubits"] for s in summaries),
        "by_kind": Counter(s["kind"] for s in summaries),
        "captioned": sum(s["captioned"] for s in summaries),
        "measured": sum(s["measured"] for s in summaries),
        "seed": arguments.seed,
    }
    (arguments.output / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()

"""
Generate synthetic training data for fine-tuning the Diagram Parser.

Each example is a random circuit drawn in one of QuScribe's drawing styles,
paired with the exact OpenQASM 3 program the parser should return for it.
The prompt is the parser's own system prompt and reading instruction, so the
fine-tuned model learns the pipeline's real task and format.

There are four kinds of example:

* circuit: a plain random circuit;
* visible_box: a labelled group whose gates are drawn (between labelled
    barriers, as papers draw oracles), declared as a ``gate`` in the answer;
* defined_box: a labelled solid box whose contents only the caption or the
    paper text gives, so the model learns to declare it from the text;
* opaque_box: a solid box nothing defines, whose answer is
    ``UNDERSPECIFIED: ...``, so fine-tuning does not unlearn abstention;
* standard_box: a solid box with a standard name (QFT, QFT†, Toffoli,
    Fredkin, CCZ, Grover diffusion), a tensor power (H^⊗n, X^⊗n) or a Pauli
    exponential (e^{-iπ/8 Z}), drawn in math type as papers print them,
    declared with its textbook decomposition, matching the parser prompt's
    list of standard blocks.
    These are general knowledge. Blocks that a benchmark paper defines (MAJ
    and UMA, SCS, the W-state blocks, a paper's own L, R, G or U) are never
    given here: the model must read those from the paper's text.

Some defined boxes are followed by their inverse, drawn as X† or X^-1 and
not defined anywhere: the notation alone says it undoes X. (A survey of
200 recent quant-ph papers found these compute/uncompute pairs in 7 of the
13 papers with labelled boxes.)

A defined_box's definition is worded the ways papers word them: a gate
sequence, a rotation in words, a 2x2 matrix, or a parameterised family such
as G(p) = R_y(2 arccos sqrt p) with the box drawn as G(1/3). The contents
are random, never a benchmark paper's own definitions.

Round 2 (after round 1 learned shortcuts that failed on paper figures) also
varies what surrounds the circuit:

* wire labels (``a``, ``x0``, ``anc``, ...) drawn on the wires, while the
    answer still uses ``q[i]``: round 1 copied labels into the QASM;
* an ancilla wire, often left out of a caption's qubit count, and sometimes
    an idle wire: round 1 declared too few qubits;
* long paper-style text around the figure: round 1 broke down with text;
* multi-controlled X gates (``ctrl(3) @ x``) and up to 8 qubits.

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
import math
import random
from collections import Counter
from fractions import Fraction
from math import pi
from pathlib import Path

from PIL import Image, ImageFilter
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate
from qiskit.circuit.library import (
    C3XGate,
    CCXGate,
    CHGate,
    CRXGate,
    CRYGate,
    CSwapGate,
    CXGate,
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
    COMMON_ANGLES,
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
    GateTemplate(C3XGate, 4),
)
# The renderer expands every non-standard gate with a definition, and Qiskit
# does not count "mcx" as standard, so drawn-contents examples avoid it.
TEMPLATES_WITHOUT_MCX = tuple(
    template for template in TRAINING_GATE_TEMPLATES
    if template.gate_class is not C3XGate
)
# Box labels. "U" is left out because it is a built-in OpenQASM 3 gate.
BOX_LABELS = ("U_f", "Oracle", "V", "W", "G", "B", "U_1", "Q", "L", "R")
WIRE_NAMES = "abcdefgh"
ROTATION_AXES = {"x": "rx", "y": "ry", "z": "rz"}
# The gates the parser prompt lists (stdgates.inc without sxdg, u, ...).
PROMPT_GATES = frozenset((
    "h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "rx", "ry", "rz", "p",
    "cx", "cy", "cz", "ch", "cp", "crx", "cry", "crz", "swap", "ccx", "cswap",
))
INVERSE_FRACTION = 0.3
# 2x2 matrices as papers print them, and the gate each one is.
NAMED_MATRICES = (
    ("(1/√2)[[1, 1], [1, -1]]", "h"),
    ("[[0, 1], [1, 0]]", "x"),
    ("[[0, -i], [i, 0]]", "y"),
    ("[[1, 0], [0, -1]]", "z"),
    ("[[1, 0], [0, i]]", "s"),
    ("[[1, 0], [0, e^{iπ/4}]]", "t"),
    ("(1/2)[[1+i, 1-i], [1-i, 1+i]]", "sx"),
)
# Parameterised families: how the paper writes the family, the gate it
# means, the angle for parameter value x, and how the drawn box shows x.
PARAMETER_FAMILIES = (
    ("{label}(p) = R_y(2 arccos √p)", "ry",
     lambda x: 2 * math.acos(math.sqrt(x)), "{n}/{d}"),
    ("{label}(p) = R_z(2πp)", "rz", lambda x: 2 * pi * x, "{n}/{d}"),
    ("{label}(θ) is a rotation about the y axis by θ", "ry",
     lambda x: pi * x, "{n}π/{d}"),
    ("{label}(φ) = diag(1, e^{{iφ}})", "p", lambda x: pi * x, "{n}π/{d}"),
)
FAMILY_FRACTIONS = ((1, 2), (1, 3), (2, 3), (1, 4), (3, 4), (1, 5))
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
COMMON_ANGLES_NONZERO = tuple(
    angle for angle in COMMON_ANGLES if abs(angle) > 1e-9
)
EQUIVALENCE_FIDELITY = 0.99
QASM_HEADER = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
LABEL_WORDS = ("in", "out", "anc", "flag", "data", "aux", "ctrl", "tgt")
ANCILLA_CAPTIONS = (
    "Oracle circuit acting on {n} input qubits.",
    "The {n}-qubit circuit studied in this section.",
    "Circuit for a {n}-bit function. The bottom wire is a work qubit.",
)
PAPER_SENTENCES = (
    "We implement the protocol on a superconducting quantum processor.",
    "Each circuit was executed {shots} times to estimate the outcome "
    "probabilities.",
    "Two-qubit gate fidelities on the device exceed {fidelity} percent.",
    "The results agree with the ideal simulation within statistical error.",
    "Readout errors were mitigated with a calibration matrix.",
    "This construction generalises to any number of input qubits.",
    "Previous work required substantially deeper circuits for the same task.",
    "The total gate count scales linearly with the problem size.",
    "We compare the measured distribution with the theoretical prediction.",
    "Section {section} discusses the effect of decoherence on this result.",
    "The algorithm succeeds with high probability after a single query.",
    "Figure {fig} shows the experimental histogram for each input.",
    "All single-qubit rotations are implemented virtually where possible.",
    "The compiled circuit respects the connectivity of the hardware.",
)


def angle_text(angle: float) -> str:
    """
    Write an angle as a multiple of pi, the way the prompt asks for.

    Args:
        angle: The angle in radians.

    Returns:
        str: E.g. ``pi/4``, ``-pi/2``, ``3*pi/4`` or ``pi``; a decimal with
            six places when it is not a simple fraction of pi.
    """
    ratio = Fraction(angle / pi).limit_denominator(MAX_ANGLE_DENOMINATOR)
    if abs(float(ratio) * pi - angle) > 1e-9:
        return f"{angle:.6f}"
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
    if name == "mcx":
        head = f"ctrl({len(operands) - 1}) @ x"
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
        if operation.name in STANDARD_GATE_NAMES or operation.name == "mcx":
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


def place_gate(
    circuit: QuantumCircuit,
    gate: Gate,
    rng: random.Random,
    after: Gate | None = None,
) -> QuantumCircuit:
    """
    Insert a gate on adjacent wires at a random point in the circuit.

    Args:
        circuit: The circuit.
        gate: The gate (a labelled box).
        rng: The random source.
        after: If given, insert somewhere after this gate (e.g. an inverse
            box after the box it undoes).

    Returns:
        QuantumCircuit: The circuit with the gate inserted.
    """
    first = rng.randint(0, circuit.num_qubits - gate.num_qubits)
    targets = list(range(first, first + gate.num_qubits))
    earliest = 0
    if after is not None:
        earliest = 1 + next(
            index for index, instruction in enumerate(circuit.data)
            if instruction.operation is after
        )
    position = rng.randint(earliest, len(circuit.data))
    placed = circuit.copy_empty_like()
    for index, instruction in enumerate(circuit.data):
        if index == position:
            placed.append(gate, targets)
        placed.append(instruction)
    if position == len(circuit.data):
        placed.append(gate, targets)
    return placed


def standard_block(rng: random.Random, max_width: int) -> Gate | None:
    """
    Make a box with a standard name and its textbook contents.

    A family is picked first (QFT, QFT†, Toffoli, Fredkin, CCZ, diffusion,
    a tensor power such as H^⊗n, or a Pauli exponential such as
    e^{-iπ/8 Z}), then a width that fits, so each family is equally common.

    Args:
        rng: The random source.
        max_width: Most wires the box may span.

    Returns:
        Gate | None: The box (drawn with its display label, declared under
            a QASM-safe name), or None if nothing fits.
    """
    families = {}
    qft_widths = range(2, min(4, max_width) + 1)
    if qft_widths:
        families["QFT"] = [("QFT", "QFT", textbook_qft(w)) for w in qft_widths]
        families["QFT_dagger"] = [
            ("QFT_dagger", "QFT†", textbook_qft(w).inverse())
            for w in qft_widths
        ]
        families["tensor"] = [
            tensor_power(rng, w) for w in qft_widths
        ]
    if max_width >= 3:
        toffoli = QuantumCircuit(3)
        toffoli.ccx(0, 1, 2)
        fredkin = QuantumCircuit(3)
        fredkin.cswap(0, 1, 2)
        ccz = QuantumCircuit(3)
        ccz.h(2)
        ccz.ccx(0, 1, 2)
        ccz.h(2)
        families["Toffoli"] = [("Toffoli", "Toffoli", toffoli)]
        families["Fredkin"] = [("Fredkin", "Fredkin", fredkin)]
        families["CCZ"] = [("CCZ", "CCZ", ccz)]
    diffusion_widths = range(2, min(3, max_width) + 1)
    if diffusion_widths:
        families["Diffusion"] = [
            ("Diffusion", "Diffusion", diffusion(w)) for w in diffusion_widths
        ]
    families["exponential"] = [pauli_exponential(rng)]
    family = rng.choice(sorted(families))
    name, label, contents = rng.choice(families[family])
    contents = contents.copy()
    contents.name = name
    return contents.to_gate(label=label)


def tensor_power(
    rng: random.Random, width: int
) -> tuple[str, str, QuantumCircuit]:
    """
    A box such as H^⊗3 (or H^⊗n): the same gate on every wire it spans.

    Args:
        rng: The random source.
        width: Number of wires.

    Returns:
        tuple[str, str, QuantumCircuit]: Gate name, drawn label, contents.
    """
    gate = rng.choice(("h", "x"))
    power = rng.choice((str(width), "n"))
    contents = QuantumCircuit(width)
    getattr(contents, gate)(list(range(width)))
    label = rf"${gate.upper()}^{{\otimes {power}}}$"
    return f"{gate.upper()}_all", label, contents


def pauli_exponential(rng: random.Random) -> tuple[str, str, QuantumCircuit]:
    """
    A one-wire box such as e^{-iπ/8 Z}: exp(-iθP) is the rotation rp(2θ),
    and exp(+iθP) is rp(-2θ).

    Args:
        rng: The random source.

    Returns:
        tuple[str, str, QuantumCircuit]: Gate name, drawn label, contents.
    """
    pauli = rng.choice("XYZ")
    theta = rng.choice((pi / 8, pi / 4, pi / 2, pi / 3, pi / 6))
    sign = rng.choice((-1, 1))
    contents = QuantumCircuit(1)
    getattr(contents, ROTATION_AXES[pauli.lower()])(-2 * sign * theta, 0)
    shown = "-i" if sign < 0 else "i"
    angle = angle_words(theta).replace("π", r"\pi")
    label = rf"$e^{{{shown}{angle}\,{pauli}}}$"
    return f"exp_{pauli}", label, contents


def plain_label(label: str) -> str:
    """
    Turn a math-type label into plain text for the ASCII-art style, which
    sizes boxes by the raw string and cannot typeset math.

    Args:
        label: E.g. ``$e^{-i\\pi/8\\,Y}$``, ``$H^{\\otimes n}$`` or
            ``$U_f^{\\dagger}$``.

    Returns:
        str: E.g. ``exp(-iπ/8 Y)``, ``H^⊗n`` or ``U_f†``.
    """
    text = label.strip("$")
    for latex, plain in ((r"^{\dagger}", "†"), (r"^{-1}", "^-1"),
                         (r"\otimes ", "⊗"), (r"\pi", "π"), (r"\,", " ")):
        text = text.replace(latex, plain)
    if text.startswith("e^{"):
        return f"exp({text[3:-1]})"
    return text.replace("{", "").replace("}", "")


def inverse_box(box: Gate, label: str, rng: random.Random) -> Gate | None:
    """
    The inverse of a defined box, drawn as ``label†`` or ``label^-1``.

    Papers often apply a block and later undo it (compute, then uncompute)
    and define only the block itself; the inverse is implied by notation.

    Args:
        box: The defined box.
        label: Its drawn label (no parentheses).
        rng: The random source.

    Returns:
        Gate | None: The inverse box, or None when its contents would need
            a gate the prompt does not list (sx inverts to sxdg).
    """
    contents = box.definition.inverse()
    if any(i.operation.name not in PROMPT_GATES for i in contents.data):
        return None
    if rng.random() < 0.7:
        contents.name, shown = f"{box.name}_dagger", rf"${label}^{{\dagger}}$"
    else:
        contents.name, shown = f"{box.name}_inv", rf"${label}^{{-1}}$"
    return contents.to_gate(label=shown)


def textbook_qft(width: int) -> QuantumCircuit:
    """
    The QFT as textbooks draw it, top wire most significant (Nielsen &
    Chuang Fig. 5.1): H on each wire, then controlled phases from the wires
    below, then swaps that reverse the wire order.

    Args:
        width: Number of qubits.

    Returns:
        QuantumCircuit: The QFT in h, cp and swap.
    """
    circuit = QuantumCircuit(width)
    for target in range(width):
        circuit.h(target)
        for control in range(target + 1, width):
            circuit.cp(pi / 2 ** (control - target), control, target)
    for wire in range(width // 2):
        circuit.swap(wire, width - 1 - wire)
    return circuit


def diffusion(width: int) -> QuantumCircuit:
    """
    Grover's diffusion operator, written with standard gates.

    Args:
        width: Number of qubits (2 or 3).

    Returns:
        QuantumCircuit: H and X on all wires, a multi-controlled Z (as
            H-CX-H or H-CCX-H on the last wire), then X and H again.
    """
    circuit = QuantumCircuit(width)
    wires = list(range(width))
    circuit.h(wires)
    circuit.x(wires)
    circuit.h(width - 1)
    if width == 2:
        circuit.cx(0, 1)
    else:
        circuit.ccx(0, 1, 2)
    circuit.h(width - 1)
    circuit.x(wires)
    circuit.h(wires)
    return circuit


def angle_words(angle: float) -> str:
    """
    Write an angle the way a paper prints it, e.g. ``3π/4``.

    Args:
        angle: The angle in radians.

    Returns:
        str: The angle with π.
    """
    return angle_text(angle).replace("*pi", "π").replace("pi", "π")


def defined_box(
    rng: random.Random, max_width: int
) -> tuple[Gate, str, str]:
    """
    Make a box whose meaning only the text gives, and that text.

    Args:
        rng: The random source.
        max_width: Most wires the box may span.

    Returns:
        tuple[Gate, str, str]: The box, its drawn label, and a sentence
            defining it in one of four wordings.
    """
    label = rng.choice(BOX_LABELS)
    wording = rng.choice(("sequence", "rotation", "matrix", "family"))
    contents = QuantumCircuit(1)
    if wording == "rotation":
        axis = rng.choice(tuple(ROTATION_AXES))
        angle = rng.choice(COMMON_ANGLES_NONZERO)
        getattr(contents, ROTATION_AXES[axis])(angle, 0)
        text = (f"{label} denotes a rotation about the {axis} axis by "
                f"{angle_words(angle)}.")
    elif wording == "matrix":
        matrix, gate_name = rng.choice(NAMED_MATRICES)
        getattr(contents, gate_name)(0)
        text = f"Here {label} = {matrix}."
    elif wording == "family":
        pattern, gate_name, angle_of, shown = rng.choice(PARAMETER_FAMILIES)
        numerator, denominator = rng.choice(FAMILY_FRACTIONS)
        getattr(contents, gate_name)(angle_of(numerator / denominator), 0)
        value = shown.format(n=numerator, d=denominator).replace("1π", "π")
        text = (pattern.format(label=label)
                + f"; the box drawn as {label}({value}) is one instance.")
        label = f"{label}({value})"
    else:
        width = rng.randint(1, min(3, max_width))
        templates = [t for t in TRAINING_GATE_TEMPLATES
                     if t.qubit_count <= width]
        contents = RandomCircuitGenerator(rng, templates).generate(
            width, rng.randint(1, 3), add_measurements=False
        )
        text = rng.choice(DEFINITION_CAPTIONS).format(
            label=label, k=width, body=gate_body(contents).rstrip(";"),
        )
    contents.name = qasm_name(label)
    return contents.to_gate(label=label), label, text


def qasm_name(label: str) -> str:
    """
    Turn a drawn label such as ``G(1/3)`` into a gate name (``G``).

    Args:
        label: The label.

    Returns:
        str: Letters, digits and underscores only.
    """
    return label.split("(", 1)[0]


def with_wire_labels(
    circuit: QuantumCircuit, rng: random.Random
) -> QuantumCircuit:
    """
    Copy a circuit onto named registers, so the drawing labels its wires.

    The answer is unchanged: canonical_qasm numbers wires q[0], q[1], ...
    from the top, whatever the labels say.

    Args:
        circuit: The circuit (one register q).
        rng: The random source.

    Returns:
        QuantumCircuit: The same gates on registers such as a, b, c or
            x (data) plus anc.
    """
    count = circuit.num_qubits
    scheme = rng.choice(("letters", "indexed", "data_ancilla", "words"))
    if scheme == "data_ancilla" and count > 1:
        registers = [QuantumRegister(count - 1, rng.choice("xd")),
                     QuantumRegister(1, rng.choice(("anc", "a", "y")))]
    elif scheme == "words" and count <= len(LABEL_WORDS):
        names = rng.sample(LABEL_WORDS, count)
        registers = [QuantumRegister(1, name) for name in names]
    elif scheme == "indexed":
        prefix = rng.choice("xqd")
        registers = [QuantumRegister(1, f"{prefix}{i}") for i in range(count)]
    else:
        registers = [QuantumRegister(1, chr(ord("a") + i))
                     for i in range(count)]
    labelled = QuantumCircuit(*registers, *circuit.cregs,
                              global_phase=circuit.global_phase)
    labelled.compose(circuit, qubits=labelled.qubits,
                     clbits=labelled.clbits, inplace=True)
    return labelled


def add_ancilla(circuit: QuantumCircuit, rng: random.Random) -> QuantumCircuit:
    """
    Add a work qubit at the bottom that the data qubits write into.

    Args:
        circuit: The data-qubit circuit.
        rng: The random source.

    Returns:
        QuantumCircuit: One wire wider: the ancilla is prepared (X, or X then
            H), targeted by one or two controlled X gates, and sometimes
            unprepared again.
    """
    data = circuit.num_qubits
    widened = QuantumCircuit(data + 1)
    ancilla = data
    prepare_h = rng.random() < 0.5
    widened.x(ancilla)
    if prepare_h:
        widened.h(ancilla)
    split = rng.randint(0, len(circuit.data))
    for index, instruction in enumerate(circuit.data):
        if index == split:
            add_ancilla_target(widened, data, rng)
        widened.append(instruction.operation, [
            widened.qubits[circuit.find_bit(q).index]
            for q in instruction.qubits
        ])
    add_ancilla_target(widened, data, rng)
    if prepare_h and rng.random() < 0.5:
        widened.h(ancilla)
    return widened


def add_ancilla_target(
    circuit: QuantumCircuit, data: int, rng: random.Random
) -> None:
    """
    Append a controlled X from some data qubits onto the ancilla.

    Args:
        circuit: The widened circuit, changed in place.
        data: Number of data qubits (the ancilla is the last wire).
        rng: The random source.
    """
    controls = sorted(rng.sample(range(data), rng.randint(1, min(3, data))))
    gate = {1: CXGate, 2: CCXGate, 3: C3XGate}[len(controls)]()
    circuit.append(gate, [*controls, data])


def add_idle_wire(
    circuit: QuantumCircuit, rng: random.Random
) -> QuantumCircuit:
    """
    Insert a wire that no gate touches.

    Args:
        circuit: The circuit.
        rng: The random source.

    Returns:
        QuantumCircuit: One wire wider, with an empty wire somewhere.
    """
    idle = rng.randint(0, circuit.num_qubits)
    widened = QuantumCircuit(circuit.num_qubits + 1)
    keep = [i for i in range(circuit.num_qubits + 1) if i != idle]
    widened.compose(circuit, qubits=keep, inplace=True)
    return widened


def paper_text(rng: random.Random, definition: str = "") -> str:
    """
    Write generic paper-style paragraphs that say nothing about the gates
    (and optionally contain one sentence that defines a box).

    Args:
        rng: The random source.
        definition: A sentence to hide among the others, or "".

    Returns:
        str: Two or three paragraphs.
    """
    sentences = [
        sentence.format(shots=rng.choice((1024, 4096, 8192)),
                        fidelity=rng.choice((98, 99, 99.5)),
                        section=rng.randint(2, 6), fig=rng.randint(2, 9))
        for sentence in rng.sample(PAPER_SENTENCES, rng.randint(6, 10))
    ]
    if definition:
        sentences.insert(rng.randint(0, len(sentences)), definition)
    cut = len(sentences) // 2
    return " ".join(sentences[:cut]) + "\n\n" + " ".join(sentences[cut:])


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


def user_prompt(
    instruction: str,
    figure: ImagePayload,
    caption: str,
    text: str = ""
) -> str:
    """
    Build the user text exactly as the parser sends it.

    Args:
        instruction: The reading instruction.
        figure: The figure (needed to build the message; not in the text).
        caption: The figure caption, or "".
        text: Paper text around the figure, or "".

    Returns:
        str: The user message text.
    """
    message = build_figure_message(
        CircuitInput(figure=figure, caption=caption, paper_text=text),
        True,
        instruction,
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

    kind, caption, text, show_contents = "circuit", "", "", False
    data_qubits = qubit_count
    draw = rng.random()
    opaque_until = arguments.opaque_box_fraction
    defined_until = opaque_until + arguments.box_fraction
    standard_until = defined_until + arguments.standard_box_fraction
    visible_until = standard_until + arguments.visible_box_fraction
    if draw < opaque_until:
        circuit, label, _ = insert_box(circuit, rng, defined=False)
        kind = "opaque_box"
        answer = (
            f"{UNDERSPECIFIED_MARKER} the box labelled {label} is a solid "
            f"block with no gates drawn inside, and no caption or text "
            f"defines it."
        )
    else:
        if draw < defined_until:
            box, label, definition = defined_box(rng, circuit.num_qubits)
            circuit = place_gate(circuit, box, rng)
            kind = "defined_box"
            if "(" not in label and rng.random() < INVERSE_FRACTION:
                inverse = inverse_box(box, label, rng)
                if inverse is not None:
                    circuit = place_gate(circuit, inverse, rng, after=box)
            if rng.random() < 0.5:
                caption = definition
            else:
                text = paper_text(rng, definition)
        elif draw < standard_until:
            block = standard_block(rng, circuit.num_qubits)
            if block is not None:
                circuit = place_gate(circuit, block, rng)
                kind = "standard_box"
        elif draw < visible_until:
            if any(i.operation.name == "mcx" for i in circuit.data):
                circuit = RandomCircuitGenerator(
                    rng, TEMPLATES_WITHOUT_MCX
                ).generate(qubit_count, gate_count, add_measurements=False)
            circuit, label, _ = insert_box(circuit, rng, defined=True)
            kind = "visible_box"
            show_contents = True
        if kind == "circuit" and rng.random() < arguments.ancilla_fraction:
            circuit = add_ancilla(circuit, rng)
            kind = "ancilla"
            if rng.random() < 0.5:
                caption = rng.choice(ANCILLA_CAPTIONS).format(n=data_qubits)
        if rng.random() < arguments.idle_wire_fraction:
            circuit = add_idle_wire(circuit, rng)
        if not caption and rng.random() < arguments.caption_fraction:
            caption = rng.choice(BLAND_CAPTIONS).format(n=data_qubits)
        if not text and rng.random() < arguments.paper_text_fraction:
            text = paper_text(rng)
        if rng.random() < arguments.measurement_probability:
            add_measurements(circuit, rng)
        answer = f"```qasm\n{canonical_qasm(circuit)}```"
    if kind != "opaque_box" and matches_a_reference(circuit, references):
        return None
    if rng.random() < arguments.wire_label_fraction:
        circuit = with_wire_labels(circuit, rng)

    style = rng.choice(list(DiagramStyle))
    if style is DiagramStyle.TEXT:
        for instruction in circuit.data:
            label = getattr(instruction.operation, "label", None)
            if label and label.startswith("$"):
                instruction.operation.label = plain_label(label)
    figure = Image.open(io.BytesIO(render_circuit(
        circuit, style, show_named_gate_contents=show_contents
    ).png_bytes))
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
                instruction, payload, caption, text
            )},
            {"role": "assistant", "content": answer},
        ],
    }
    summary = {
        "style": style.value + ("+scan" if is_scan else ""),
        "qubits": circuit.num_qubits,
        "gates": gate_count,
        "kind": kind,
        "captioned": bool(caption),
        "paper_text": bool(text),
        "labelled_wires": len(circuit.qregs) > 1,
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
    parser.add_argument("--max-qubits", type=int, default=7,
                        help="data qubits (an ancilla or idle wire adds one)")
    parser.add_argument("--min-gates", type=int, default=3)
    parser.add_argument("--max-gates", type=int, default=20)
    parser.add_argument("--measurement-probability", type=float, default=0.4)
    parser.add_argument("--opaque-box-fraction", type=float, default=0.02,
                        help="examples whose answer is UNDERSPECIFIED")
    parser.add_argument("--box-fraction", type=float, default=0.12,
                        help="examples with a labelled box the caption "
                        "defines")
    parser.add_argument("--standard-box-fraction", type=float, default=0.08,
                        help="examples with a QFT/Toffoli/... box to expand")
    parser.add_argument("--visible-box-fraction", type=float, default=0.15,
                        help="examples with a labelled group whose gates "
                        "are drawn")
    parser.add_argument("--ancilla-fraction", type=float, default=0.25,
                        help="plain circuits given a bottom work qubit")
    parser.add_argument("--idle-wire-fraction", type=float, default=0.06)
    parser.add_argument("--wire-label-fraction", type=float, default=0.5,
                        help="examples whose wires carry drawn labels")
    parser.add_argument("--paper-text-fraction", type=float, default=0.2,
                        help="examples given generic paper-style text")
    parser.add_argument("--caption-fraction", type=float, default=0.15,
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
        "paper_text": sum(s["paper_text"] for s in summaries),
        "labelled_wires": sum(s["labelled_wires"] for s in summaries),
        "measured": sum(s["measured"] for s in summaries),
        "seed": arguments.seed,
    }
    (arguments.output / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()

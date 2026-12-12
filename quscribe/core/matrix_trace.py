"""
Step-by-step linear algebra of a circuit: each gate's matrix, each time step
as a matrix on the whole register, the running product, and the state.

This is the "show your work" view for students and readers of a paper:

    |psi_k> = L_k |psi_(k-1)>,     U_k = L_k U_(k-1),     U = L_m ... L_2 L_1

where L_k is the matrix of time step k (all gates that can run at once).

Convention: every matrix and ket here uses the paper order, with q[0] (the
top wire) as the LEFTMOST bit, e.g. |q0 q1 q2>. Qiskit's own ``Operator``
and ``Statevector`` put q[0] RIGHTMOST, so their matrices look different.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from math import isclose, pi, sqrt

import numpy
from qiskit import QuantumCircuit
from qiskit.circuit.library import get_standard_gate_name_mapping
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import Operator, Statevector

from quscribe.core.circuit_analysis import strip_non_unitary_operations

DEFAULT_MAX_MATRIX_QUBITS = 3  # 8x8 matrices; 4 qubits gives 16x16.
MAX_TRACE_QUBITS = 10  # States are still listed (non-zero terms only).
MAX_KET_TERMS = 16
TOLERANCE = 1e-9
STANDARD_GATE_NAMES = frozenset(get_standard_gate_name_mapping())

# Exact magnitudes that appear in textbook circuits, as LaTeX.
KNOWN_MAGNITUDES = (
    (1.0, "1"),
    (1 / sqrt(2), r"\tfrac{1}{\sqrt{2}}"),
    (1 / 2, r"\tfrac{1}{2}"),
    (1 / (2 * sqrt(2)), r"\tfrac{1}{2\sqrt{2}}"),
    (1 / 4, r"\tfrac{1}{4}"),
    (sqrt(3) / 2, r"\tfrac{\sqrt{3}}{2}"),
    (1 / sqrt(3), r"\tfrac{1}{\sqrt{3}}"),
    (sqrt(2 / 3), r"\sqrt{\tfrac{2}{3}}"),
    (1 / sqrt(5), r"\tfrac{1}{\sqrt{5}}"),
    (1 / sqrt(6), r"\tfrac{1}{\sqrt{6}}"),
    (1 / sqrt(10), r"\tfrac{1}{\sqrt{10}}"),
)


@dataclass(frozen=True)
class GateMatrix:
    """
    One gate and its matrix on the wires it touches.

    Attributes:
        label: Display name with parameters and wires, e.g. ``"RY(π/2)"`` or
            ``"CP(π/4) q2→q0"`` (controls before the arrow).
        qubits: The wires it acts on, in increasing order.
        matrix: Its matrix on those wires, top wire leftmost (so a CNOT
            controlled from the lower wire looks "upside down").
    """

    label: str
    qubits: tuple[int, ...]
    matrix: numpy.ndarray


@dataclass(frozen=True)
class TraceStep:
    """
    One time step of the circuit.

    Attributes:
        index: 1-based step number.
        gates: The gates applied in this step.
        tensor_expression: The step as a tensor product, e.g. ``"H ⊗ I"``, or
            None when a gate spans wires it does not act on.
        step_matrix: The step's matrix on the whole register, or None when
            the register is too large to print.
        cumulative_matrix: Product of all steps so far, or None (as above).
        state: The state after this step, as a vector in the paper order.
    """

    index: int
    gates: tuple[GateMatrix, ...]
    tensor_expression: str | None
    step_matrix: numpy.ndarray | None
    cumulative_matrix: numpy.ndarray | None
    state: numpy.ndarray


@dataclass(frozen=True)
class CircuitTrace:
    """
    The full step-by-step trace.

    Attributes:
        qubit_count: Number of qubits.
        initial_state: The input state, paper order.
        initial_label: The input as a ket, e.g. ``"|000>"``.
        steps: The time steps.
        measured_qubits: Qubits measured at the end, in classical-bit order.
        includes_matrices: Whether full-register matrices were computed.
    """

    qubit_count: int
    initial_state: numpy.ndarray
    initial_label: str
    steps: tuple[TraceStep, ...]
    measured_qubits: tuple[int, ...]
    includes_matrices: bool

    @property
    def final_state(self) -> numpy.ndarray:
        """The output state (paper order)."""
        return self.steps[-1].state if self.steps else self.initial_state

    @property
    def final_unitary(self) -> numpy.ndarray | None:
        """The whole circuit's matrix (paper order), if computed."""
        if not self.includes_matrices:
            return None
        if not self.steps:
            return numpy.eye(2**self.qubit_count)
        return self.steps[-1].cumulative_matrix

    def outcome_probabilities(self) -> dict[str, float]:
        """
        Probabilities of the final measurement (or of every qubit if none is
        measured), bitstrings in classical-bit order.

        Returns:
            dict[str, float]: Non-zero outcomes and their probabilities.
        """
        qubits = self.measured_qubits or tuple(range(self.qubit_count))
        probabilities: dict[str, float] = {}
        for index, amplitude in enumerate(self.final_state):
            weight = abs(amplitude) ** 2
            if weight < TOLERANCE:
                continue
            bits = format(index, f"0{self.qubit_count}b")
            key = "".join(bits[qubit] for qubit in qubits)
            probabilities[key] = probabilities.get(key, 0.0) + float(weight)
        return dict(sorted(probabilities.items()))


def paper_order_matrix(operator: Operator) -> numpy.ndarray:
    """
    Return an operator's matrix with q[0] as the leftmost bit.

    Args:
        operator: A Qiskit operator (q[0] rightmost).

    Returns:
        numpy.ndarray: The same matrix in the paper order.
    """
    return operator.reverse_qargs().data


def trace_circuit(
    circuit: QuantumCircuit,
    max_matrix_qubits: int = DEFAULT_MAX_MATRIX_QUBITS,
    initial_bitstring: str | None = None,
) -> CircuitTrace:
    """
    Trace a circuit step by step.

    Args:
        circuit: The circuit (measurements, barriers and delays are skipped;
            final measurements are reported as the measured qubits).
        max_matrix_qubits: Largest register for which whole-register
            matrices are computed; larger circuits get gate matrices and
            states only.
        initial_bitstring: Input basis state, q[0] leftmost; None is all 0.

    Returns:
        CircuitTrace: The trace.

    Raises:
        ValueError: If the circuit is too large, or the input does not fit.
    """
    qubit_count = circuit.num_qubits
    if qubit_count > MAX_TRACE_QUBITS:
        raise ValueError(
            f"The trace supports up to {MAX_TRACE_QUBITS} qubits; this "
            f"circuit has {qubit_count}."
        )
    initial_bitstring = initial_bitstring or "0" * qubit_count
    if len(initial_bitstring) != qubit_count or not set(initial_bitstring) <= {
        "0",
        "1",
    }:
        raise ValueError(
            f"The input must be {qubit_count} characters of 0 and 1."
        )
    includes_matrices = qubit_count <= max_matrix_qubits
    state = Statevector.from_label(initial_bitstring[::-1])
    initial_state = state.reverse_qargs().data
    cumulative = numpy.eye(2**qubit_count, dtype=complex)
    steps: list[TraceStep] = []

    unitary_circuit = strip_non_unitary_operations(circuit)
    for layer_number, layer in enumerate(
        circuit_to_dag(unitary_circuit).layers(), start=1
    ):
        layer_circuit = dag_to_circuit(layer["graph"])
        if not layer_circuit.data:
            continue
        gates = tuple(
            sorted(
                (
                    _gate_matrix(layer_circuit, instruction)
                    for instruction in layer_circuit.data
                ),
                key=lambda gate: gate.qubits,
            )
        )
        step_matrix = cumulative_matrix = None
        if includes_matrices:
            step_matrix = paper_order_matrix(Operator(layer_circuit))
            cumulative = step_matrix @ cumulative
            cumulative_matrix = cumulative
        state = state.evolve(layer_circuit)
        steps.append(
            TraceStep(
                index=len(steps) + 1,
                gates=gates,
                tensor_expression=_tensor_expression(gates, qubit_count),
                step_matrix=step_matrix,
                cumulative_matrix=cumulative_matrix,
                state=state.reverse_qargs().data,
            )
        )

    return CircuitTrace(
        qubit_count=qubit_count,
        initial_state=initial_state,
        initial_label=f"|{initial_bitstring}\\rangle",
        steps=tuple(steps),
        measured_qubits=_measured_qubits(circuit),
        includes_matrices=includes_matrices,
    )


def _gate_matrix(layer_circuit: QuantumCircuit, instruction) -> GateMatrix:
    """
    Build one gate's matrix on its own wires, top wire leftmost.

    Args:
        layer_circuit: The circuit the instruction belongs to.
        instruction: The gate application.

    Returns:
        GateMatrix: Label, wires and matrix.
    """
    qubits = tuple(
        layer_circuit.find_bit(qubit).index for qubit in instruction.qubits
    )
    wires = tuple(sorted(qubits))
    local = QuantumCircuit(len(wires))
    local.append(
        instruction.operation, [wires.index(qubit) for qubit in qubits]
    )
    return GateMatrix(
        label=_gate_label(instruction.operation, qubits),
        qubits=wires,
        matrix=paper_order_matrix(Operator(local)),
    )


def _gate_label(operation, qubits: tuple[int, ...]) -> str:
    """
    Name a gate for display, with angles as multiples of π and, for
    multi-qubit gates, the wires in argument order (controls first).

    Args:
        operation: The Qiskit operation.
        qubits: Its wires in argument order.

    Returns:
        str: For example ``"CX q0→q1"`` or ``"RY(π/2)"``.
    """
    # Standard gates print in capitals (CX, RY); named boxes keep their name.
    name = (
        operation.name.upper()
        if operation.name in STANDARD_GATE_NAMES
        else operation.name
    )
    if operation.params:
        name += (
            "("
            + ", ".join(_angle_text(value) for value in operation.params)
            + ")"
        )
    if len(qubits) > 1:
        controls, target = qubits[:-1], qubits[-1]
        if operation.name == "swap" or not operation.name.startswith(
            ("c", "mc")
        ):
            return f"{name} {','.join(f'q{q}' for q in qubits)}"
        return f"{name} {','.join(f'q{q}' for q in controls)}→q{target}"
    return name


def _angle_text(value: object) -> str:
    """
    Write an angle as a multiple of π when it is one.

    Args:
        value: A numeric parameter (symbolic ones are returned as text).

    Returns:
        str: For example ``"π/2"``, ``"-3π/4"`` or ``"1.9106"``.
    """
    try:
        angle = float(value)
    except (TypeError, ValueError):
        return str(value)
    fraction = Fraction(angle / pi).limit_denominator(16)
    if not isclose(float(fraction) * pi, angle, abs_tol=1e-9):
        return f"{angle:.4f}".rstrip("0").rstrip(".")
    if fraction == 0:
        return "0"
    numerator = {1: "", -1: "-"}.get(
        fraction.numerator, str(fraction.numerator)
    )
    return f"{numerator}π" + (
        "" if fraction.denominator == 1 else f"/{fraction.denominator}"
    )


def _tensor_expression(
    gates: tuple[GateMatrix, ...], qubit_count: int
) -> str | None:
    """
    Write a step as a tensor product from the top wire down, e.g. "H ⊗ I ⊗ X".

    Args:
        gates: The step's gates.
        qubit_count: Number of wires.

    Returns:
        str | None: The expression, or None when a gate skips over a wire
            (then the step is not a simple tensor product in wire order).
    """
    by_first_wire = {gate.qubits[0]: gate for gate in gates}
    if any(
        gate.qubits != tuple(range(gate.qubits[0], gate.qubits[-1] + 1))
        for gate in gates
    ):
        return None
    factors: list[str] = []
    wire = 0
    while wire < qubit_count:
        gate = by_first_wire.get(wire)
        if gate is None:
            factors.append("I")
            wire += 1
        else:
            factors.append(gate.label)
            wire = gate.qubits[-1] + 1
    return " ⊗ ".join(factors)


def _measured_qubits(circuit: QuantumCircuit) -> tuple[int, ...]:
    """
    List the measured qubits in classical-bit order.

    Args:
        circuit: The circuit.

    Returns:
        tuple[int, ...]: One qubit per classical bit that is written.
    """
    by_bit: dict[int, int] = {}
    for instruction in circuit.data:
        if instruction.operation.name == "measure":
            bit = circuit.find_bit(instruction.clbits[0]).index
            by_bit[bit] = circuit.find_bit(instruction.qubits[0]).index
    return tuple(by_bit[bit] for bit in sorted(by_bit))


# --------------------------------------------------------------------------
# Formatting as Markdown with LaTeX ($$ ... $$), for the web demo and CLI.
# --------------------------------------------------------------------------


def latex_number(value: complex) -> str:
    """
    Write a matrix or state entry exactly when it is a common value.

    Args:
        value: The entry.

    Returns:
        str: LaTeX such as ``0``, ``-i``, ``\\tfrac{1}{\\sqrt{2}}``,
            ``\\tfrac{1}{2}e^{i\\pi/4}`` or a 3-decimal fallback.
    """
    magnitude = abs(value)
    if magnitude < TOLERANCE:
        return "0"
    magnitude_text = next(
        (
            text
            for known, text in KNOWN_MAGNITUDES
            if isclose(magnitude, known, abs_tol=1e-9)
        ),
        None,
    )
    eighths = numpy.angle(value) / (pi / 4)
    if magnitude_text is None or not isclose(
        eighths, round(eighths), abs_tol=1e-9
    ):
        real, imaginary = value.real, value.imag
        if abs(imaginary) < TOLERANCE:
            return f"{real:.3f}"
        if abs(real) < TOLERANCE:
            return f"{imaginary:.3f}i"
        return f"({real:.3f}{imaginary:+.3f}i)"
    phase = round(eighths) % 8
    prefix = {0: "", 2: "", 4: "-", 6: "-"}.get(phase)
    if prefix is not None:
        unit = "i" if phase in (2, 6) else ""
        body = magnitude_text if magnitude_text != "1" or not unit else ""
        return f"{prefix}{body}{unit}" if (body or unit) else f"{prefix}1"
    exponent = {1: r"i\pi/4", 3: r"3i\pi/4", 5: r"-3i\pi/4", 7: r"-i\pi/4"}[
        phase
    ]
    body = "" if magnitude_text == "1" else magnitude_text
    return f"{body}e^{{{exponent}}}"


def latex_matrix(matrix: numpy.ndarray) -> str:
    """
    Write a matrix as a LaTeX pmatrix, factoring out a shared magnitude
    (so H prints as 1/√2 times a matrix of ±1).

    Args:
        matrix: The matrix.

    Returns:
        str: LaTeX.
    """
    magnitudes = numpy.abs(matrix[numpy.abs(matrix) > TOLERANCE])
    factor = 1.0
    prefix = ""
    if (
        magnitudes.size
        and numpy.allclose(magnitudes, magnitudes[0])
        and not isclose(magnitudes[0], 1.0)
    ):
        factor_text = latex_number(complex(magnitudes[0]))
        if not factor_text[0].isdigit() or "\\" in factor_text:
            factor, prefix = float(magnitudes[0]), factor_text
    rows = [
        " & ".join(latex_number(entry / factor) for entry in row)
        for row in matrix
    ]
    return prefix + r"\begin{pmatrix}" + r" \\ ".join(rows) + r"\end{pmatrix}"


def latex_ket(state: numpy.ndarray, qubit_count: int) -> str:
    """
    Write a state as a sum of kets (q[0] leftmost), listing non-zero terms.

    Args:
        state: The state vector, paper order.
        qubit_count: Number of qubits.

    Returns:
        str: LaTeX such as
            ``\\tfrac{1}{\\sqrt{2}}(|00\\rangle + |11\\rangle)``.
    """
    terms = [
        (format(index, f"0{qubit_count}b"), amplitude)
        for index, amplitude in enumerate(state)
        if abs(amplitude) > TOLERANCE
    ]
    shown, hidden = terms[:MAX_KET_TERMS], len(terms) - MAX_KET_TERMS
    magnitudes = [abs(amplitude) for _, amplitude in shown]
    common = (
        magnitudes[0] if numpy.allclose(magnitudes, magnitudes[0]) else 1.0
    )
    factor_text = "" if isclose(common, 1.0) else latex_number(complex(common))
    pieces = []
    for position, (bits, amplitude) in enumerate(shown):
        coefficient = latex_number(amplitude / common)
        sign = ""
        if coefficient.startswith("-"):
            sign, coefficient = "-", coefficient[1:]
        elif position:
            sign = "+"
        coefficient = "" if coefficient == "1" else coefficient
        pieces.append(f"{sign} {coefficient}|{bits}\\rangle")
    body = " ".join(pieces).strip()
    if hidden > 0:
        body += rf" + \dots\ (\text{{{hidden} more terms}})"
    if factor_text and len(shown) > 1:
        return f"{factor_text}\\left({body}\\right)"
    return f"{factor_text}{body}"


def format_trace_markdown(trace: CircuitTrace) -> str:
    """
    Render a trace as Markdown with LaTeX blocks.

    Args:
        trace: The trace.

    Returns:
        str: Markdown text.
    """
    n = trace.qubit_count
    wires = " ".join(f"q_{q}" for q in range(n))
    lines = [
        "**How to read this.** Kets and matrices list the top wire first: "
        f"basis states are $|{wires}\\rangle$. (Qiskit's own `Operator` puts "
        "$q_0$ last, so its matrices look different.) Each step $L_k$ holds "
        "the gates that act at the same time; the circuit's matrix is "
        "$U = L_m \\cdots L_2 L_1$, first step on the right.",
        "",
        f"$$|\\psi_0\\rangle = {trace.initial_label}$$",
    ]
    if not trace.includes_matrices:
        lines.append(
            f"_With {n} qubits the whole-register matrices "
            f"({2**n}×{2**n}) are too large to print; each gate's own "
            "matrix and the state after every step are shown._"
        )
    for step in trace.steps:
        gate_names = ", ".join(gate.label for gate in step.gates)
        lines += ["", f"#### Step {step.index}: {gate_names}"]
        for gate in step.gates:
            spans_register = (
                len(gate.qubits) == n and step.step_matrix is not None
            )
            if (
                gate.matrix.shape[0] <= 2**DEFAULT_MAX_MATRIX_QUBITS
                and not spans_register
            ):
                wires_text = ", ".join(f"q_{q}" for q in gate.qubits)
                lines.append(
                    f"$${latex_label(gate.label)} \\text{{ on }} "
                    f"{wires_text} = {latex_matrix(gate.matrix)}$$"
                )
        if step.step_matrix is not None:
            expression = (
                f" = {_latex_text_math(step.tensor_expression)}"
                if step.tensor_expression
                else ""
            )
            lines.append(
                f"$$L_{{{step.index}}}{expression} = "
                f"{latex_matrix(step.step_matrix)}$$"
            )
            if step.index > 1:
                lines.append(
                    f"$$U_{{{step.index}}} = "
                    f"L_{{{step.index}}}U_{{{step.index - 1}}} "
                    f"= {latex_matrix(step.cumulative_matrix)}$$"
                )
        lines.append(
            f"$$|\\psi_{{{step.index}}}\\rangle = L_{{{step.index}}}"
            f"|\\psi_{{{step.index - 1}}}\\rangle = "
            f"{latex_ket(step.state, n)}$$"
        )
    lines += ["", "#### Result"]
    if trace.final_unitary is not None:
        lines.append(f"$$U = {latex_matrix(trace.final_unitary)}$$")
    lines.append(
        f"$$|\\psi_{{\\text{{out}}}}\\rangle = U{trace.initial_label} = "
        f"{latex_ket(trace.final_state, n)}$$"
    )
    measured = trace.measured_qubits or tuple(range(n))
    label = (
        "Measured" if trace.measured_qubits else "If every qubit is measured"
    )
    lines += [
        "",
        f"{label} (qubits {', '.join(f'q{q}' for q in measured)}, in that "
        "order):",
        "",
        "| Outcome | Probability |",
        "|---|---|",
        *(
            f"| {outcome} | {probability:.4f} |"
            for outcome, probability in trace.outcome_probabilities().items()
        ),
    ]
    return "\n".join(lines)


def latex_label(label: str) -> str:
    """
    Turn a gate label such as "CX q0→q1" or "RY(-π/2)" into LaTeX math.

    Args:
        label: The display label.

    Returns:
        str: For example ``\\mathrm{CX}\\ q_{0}\\to q_{1}``.
    """
    head, _, wires = label.partition(" ")
    name, _, parameters = head.partition("(")
    latex = r"\mathrm{" + name.replace("_", r"\_") + "}"
    if parameters:
        latex += "(" + parameters.replace("π", r"\pi ")
    if wires:
        latex += r"\ " + re.sub(r"q(\d+)", r"q_{\1}", wires).replace(
            "→", r"\to "
        )
    return latex


def _latex_text_math(expression: str) -> str:
    """Turn "H ⊗ I" into LaTeX math."""
    return r" \otimes ".join(
        latex_label(factor) for factor in expression.split(" ⊗ ")
    )

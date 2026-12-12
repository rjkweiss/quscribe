"""
Tests for the step-by-step matrix trace (requires Qiskit).
"""

import numpy
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from quscribe.core.matrix_trace import (
    format_trace_markdown,
    latex_number,
    paper_order_matrix,
    trace_circuit,
)


def bell_circuit() -> QuantumCircuit:
    """
    Build the Bell-state circuit with measurements.

    Returns:
        QuantumCircuit: H on q[0], CX q[0]->q[1], both measured.
    """
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    return circuit


def test_steps_states_and_final_unitary() -> None:
    """
    Two steps; the state after each matches the textbook; U equals the
    circuit's operator in the paper order.
    """
    trace = trace_circuit(bell_circuit())
    assert [step.tensor_expression for step in trace.steps] == [
        "H ⊗ I",
        "CX q0→q1",
    ]
    half = 1 / numpy.sqrt(2)
    assert numpy.allclose(
        trace.steps[0].state, [half, 0, half, 0]
    )  # |00>+|10>
    assert numpy.allclose(trace.final_state, [half, 0, 0, half])  # |00>+|11>
    unitary_part = bell_circuit().remove_final_measurements(inplace=False)
    assert numpy.allclose(
        trace.final_unitary, paper_order_matrix(Operator(unitary_part))
    )
    assert trace.outcome_probabilities() == pytest.approx(
        {"00": 0.5, "11": 0.5}
    )


def test_gate_matrix_uses_top_wire_first() -> None:
    """
    A CNOT controlled from the lower wire is shown in wire order, so it
    swaps |01> and |11> (not |10> and |11> as a top-controlled CNOT does).
    """
    circuit = QuantumCircuit(2)
    circuit.cx(1, 0)
    (gate,) = trace_circuit(circuit).steps[0].gates
    assert gate.label == "CX q1→q0"
    expected = numpy.array(
        [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]]
    )
    assert numpy.allclose(gate.matrix, expected)


def test_large_register_skips_full_matrices_but_keeps_states() -> None:
    """
    Above the matrix limit, states are still traced.
    """
    circuit = QuantumCircuit(5)
    circuit.h(0)
    for target in range(1, 5):
        circuit.cx(0, target)
    trace = trace_circuit(circuit, max_matrix_qubits=3)
    assert trace.final_unitary is None
    assert trace.outcome_probabilities() == pytest.approx(
        {"00000": 0.5, "11111": 0.5}
    )
    assert "too large to print" in format_trace_markdown(trace)


def test_input_state_and_exact_numbers() -> None:
    """
    A chosen input is used, and common values print exactly.
    """
    circuit = QuantumCircuit(1)
    circuit.h(0)
    trace = trace_circuit(circuit, initial_bitstring="1")
    assert numpy.allclose(
        trace.final_state, [1 / numpy.sqrt(2), -1 / numpy.sqrt(2)]
    )
    assert latex_number(-1j) == "-i"
    assert latex_number(1 / numpy.sqrt(2)) == r"\tfrac{1}{\sqrt{2}}"
    assert latex_number(numpy.exp(-1j * numpy.pi / 4)) == r"e^{-i\pi/4}"
    with pytest.raises(ValueError, match="characters of 0 and 1"):
        trace_circuit(circuit, initial_bitstring="01")

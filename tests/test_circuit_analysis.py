"""
Tests for unitary comparison and gate-level diffs (requires Qiskit).
"""

import pytest
from qiskit import QuantumCircuit

from quscribe.core import circuit_analysis
from quscribe.core.circuit_analysis import compare_circuits, unitary_fidelity

THRESHOLD = 0.99


def bell_circuit() -> QuantumCircuit:
    """
    Build the Bell-state preparation circuit.

    Returns:
        QuantumCircuit: H on q[0] followed by CX from q[0] to q[1].
    """
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    return circuit


def test_different_decompositions_are_equivalent() -> None:
    """
    CZ equals H-CX-H on the target, despite different gate lists.

    Returns:
        None.
    """
    controlled_z = QuantumCircuit(2)
    controlled_z.cz(0, 1)
    decomposed = QuantumCircuit(2)
    decomposed.h(1)
    decomposed.cx(0, 1)
    decomposed.h(1)
    assert compare_circuits(decomposed, controlled_z, THRESHOLD).is_equivalent


def test_missing_gate_is_reported_by_name_and_qubits() -> None:
    """
    A dropped CX is named, with its qubits, in the differences.

    Returns:
        None.
    """
    missing_cx = QuantumCircuit(2)
    missing_cx.h(0)
    comparison = compare_circuits(
        missing_cx, bell_circuit(), THRESHOLD, "the figure"
    )
    assert not comparison.is_equivalent
    assert any(
        "cx on q[0], q[1]" in difference and "Missing" in difference
        for difference in comparison.differences
    )


def test_reversed_control_is_detected() -> None:
    """
    Swapping control and target changes the unitary.

    Returns:
        None.
    """
    reversed_control = QuantumCircuit(2)
    reversed_control.h(0)
    reversed_control.cx(1, 0)
    assert not compare_circuits(
        reversed_control, bell_circuit(), THRESHOLD).is_equivalent


def test_measurements_are_ignored_and_qubit_mismatch_scores_zero() -> None:
    """
    Final measurements do not affect fidelity; differing widths score 0.

    Returns:
        None.
    """
    measured = bell_circuit()
    measured.measure_all()
    assert unitary_fidelity(measured, bell_circuit()) == pytest.approx(1.0)
    assert unitary_fidelity(QuantumCircuit(3), bell_circuit()) == 0.0


def ghz_chain(qubit_count: int) -> QuantumCircuit:
    """
    Build an H followed by a CX chain, a cheap circuit of any width.

    Args:
        qubit_count: Number of qubits.

    Returns:
        QuantumCircuit: H on q[0], then CX q[i] -> q[i+1] down the register.
    """
    circuit = QuantumCircuit(qubit_count)
    circuit.h(0)
    for qubit in range(qubit_count - 1):
        circuit.cx(qubit, qubit + 1)
    return circuit


def test_large_circuits_are_compared_without_building_matrices() -> None:
    """
    At 14 qubits a full unitary would be 16384 x 16384 (about 4 GB); the
    random-state comparison still tells equal and unequal circuits apart.
    """
    reference = ghz_chain(14)
    rewritten = ghz_chain(14)
    rewritten.cz(3, 9)
    rewritten.h(9)
    rewritten.cx(3, 9)
    rewritten.h(9)  # CZ then H-CX-H on the same pair: identity overall.
    assert unitary_fidelity(rewritten, reference) == pytest.approx(1.0)

    missing_gate = ghz_chain(14)
    missing_gate.data.pop(7)
    # Dropping one CX leaves U^dagger V equivalent to a CX, with trace d/2,
    # so the exact process fidelity is 1/4.
    assert unitary_fidelity(missing_gate, reference) == pytest.approx(
        0.25, abs=0.02
    )
    assert not compare_circuits(
        missing_gate, reference, THRESHOLD
    ).is_equivalent


def test_random_state_estimate_agrees_with_the_exact_fidelity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Forcing the estimate on a small circuit gives the exact answer for
    equal circuits and a clearly low one for a different circuit.
    """
    exact_equal = unitary_fidelity(ghz_chain(4), ghz_chain(4))
    different = ghz_chain(4)
    different.x(2)
    exact_different = unitary_fidelity(different, ghz_chain(4))
    monkeypatch.setattr(circuit_analysis, "MAX_EXACT_UNITARY_QUBITS", 2)
    assert unitary_fidelity(ghz_chain(4), ghz_chain(4)) == pytest.approx(
        exact_equal
    )
    estimate = unitary_fidelity(different, ghz_chain(4))
    # The estimate is (d F + 1) / (d + 1) up to sampling noise, d = 16.
    assert estimate == pytest.approx((16 * exact_different + 1) / 17, abs=0.1)


def test_measurement_maps_are_compared_when_asked() -> None:
    """
    Measuring the wrong qubit leaves the unitary unchanged but is caught;
    register names do not matter, only qubit and bit positions.
    """
    measured_right = bell_circuit()
    measured_right.measure_all()  # Register "meas"; q[i] -> bit i.
    measured_wrong = QuantumCircuit(2, 2)
    measured_wrong.h(0)
    measured_wrong.cx(0, 1)
    measured_wrong.measure(0, 1)
    measured_wrong.measure(1, 0)
    named_c = QuantumCircuit(2, 2)
    named_c.h(0)
    named_c.cx(0, 1)
    named_c.measure([0, 1], [0, 1])

    assert compare_circuits(
        measured_wrong, measured_right, THRESHOLD
    ).is_equivalent
    comparison = compare_circuits(
        measured_wrong, measured_right, THRESHOLD, compare_measurements=True
    )
    assert not comparison.is_equivalent
    assert not comparison.measurements_match
    assert any(
        "measure q[0] into c[1]" in text for text in comparison.differences
    )
    assert compare_circuits(
        named_c, measured_right, THRESHOLD, compare_measurements=True
    ).is_equivalent

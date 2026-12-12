"""
Tests for paper-claim parsing and evaluation (requires Qiskit).
"""

import json

import numpy
import pytest
from qiskit import QuantumCircuit

from quscribe.components.verification.behavioral import (
    ClaimTolerances,
    parse_claims,
)
from quscribe.core.circuit_analysis import simulate_statevector
from quscribe.errors import ResponseValidationError

TOLERANCES = ClaimTolerances()


def claims_response(*claims: dict) -> str:
    """
    Wrap claim dictionaries in a fenced JSON reply.

    Args:
        *claims: The claim entries.

    Returns:
        str: A model-style reply.
    """
    return "```json\n" + json.dumps({"claims": list(claims)}) + "\n```"


def evaluate_single_claim(circuit: QuantumCircuit, claim: dict) -> bool:
    """
    Parse one claim and evaluate it on a circuit.

    Args:
        circuit: The circuit to simulate.
        claim: The claim entry.

    Returns:
        bool: Whether the claim holds.
    """
    (parsed_claim,) = parse_claims(claims_response(claim), TOLERANCES)
    return parsed_claim.evaluate(simulate_statevector(circuit)).passed


def bell_circuit() -> QuantumCircuit:
    """
    Build the Bell-state preparation circuit.

    Args:
        None.

    Returns:
        QuantumCircuit: H on q[0] followed by CX from q[0] to q[1].
    """
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    return circuit


def test_bell_distribution_and_state_claims_hold() -> None:
    """
    Correct distribution and output-state claims pass on a Bell circuit.

    Args:
        None.

    Returns:
        None.
    """
    assert evaluate_single_claim(bell_circuit(), {
        "kind": "probability_distribution",
        "description": "Bell",
        "probabilities": {"00": 0.5, "11": 0.5},
    })

    assert evaluate_single_claim(bell_circuit(), {
        "kind": "output_state",
        "description": "Bell",
        "amplitudes": {"00": [0.7071, 0], "11": [0.7071, 0]},
    })


def test_wrong_relative_phase_fails_state_claim() -> None:
    """
    A minus sign on |11> makes an orthogonal state, so the claim fails.

    Args:
        None.

    Returns:
        None.
    """
    assert not evaluate_single_claim(bell_circuit(), {
        "kind": "output_state",
        "description": "Bell",
        "amplitudes": {"00": 0.7071, "11": -0.7071},
    })


def test_bitstrings_put_qubit_zero_leftmost() -> None:
    """
    X on q[0] gives "10" in the conventional order, not Qiskit's "01".

    Args:
        None.

    Returns:
        None.
    """
    flip_first_qubit = QuantumCircuit(2)
    flip_first_qubit.x(0)
    assert evaluate_single_claim(
        flip_first_qubit,
        {"kind": "probability_distribution", "probabilities": {"10": 1.0}}
    )

    assert not evaluate_single_claim(
        flip_first_qubit,
        {"kind": "probability_distribution", "probabilities": {"01": 1.0}}
    )


def test_marginal_distribution_on_listed_qubits() -> None:
    """
    A claim about a subset of qubits uses the marginal distribution.

    Args:
        None.

    Returns:
        None.
    """
    flip_last_qubit = QuantumCircuit(3)
    flip_last_qubit.x(2)
    assert evaluate_single_claim(flip_last_qubit, {
        "kind": "probability_distribution",
        "qubits": [2, 0],
        "probabilities": {"10": 1.0},
    })


def test_qubit_count_claim_and_unknown_kinds() -> None:
    """
    Qubit counts are compared; unsupported kinds are skipped.

    Args:
        None.

    Returns:
        None.
    """
    claims = parse_claims(claims_response(
        {"kind": "qubit_count", "value": 3}, {"kind": "gate_count", "value": 7}
    ), TOLERANCES)
    assert len(claims) == 1
    assert not claims[0].evaluate(simulate_statevector(bell_circuit())).passed


def test_malformed_claim_raises_feedback_error() -> None:
    """
    A non-binary bitstring is rejected so the model can fix it.

    Args:
        None.

    Returns:
        None.
    """
    with pytest.raises(ResponseValidationError, match="0s and 1s"):
        parse_claims(
            claims_response(
                {
                    "kind": "probability_distribution",
                    "probabilities": {"0a": 1.0}
                }
            ),
            TOLERANCES
        )


def toffoli_decomposition() -> QuantumCircuit:
    """
    Build the standard 15-gate Toffoli decomposition.

    Returns:
        QuantumCircuit: A circuit equal to CCX on qubits 0, 1 -> 2.
    """
    circuit = QuantumCircuit(3)
    circuit.h(2)
    circuit.cx(1, 2)
    circuit.tdg(2)
    circuit.cx(0, 2)
    circuit.t(2)
    circuit.cx(1, 2)
    circuit.tdg(2)
    circuit.cx(0, 2)
    circuit.t(1)
    circuit.t(2)
    circuit.h(2)
    circuit.cx(0, 1)
    circuit.t(0)
    circuit.tdg(1)
    circuit.cx(0, 1)
    return circuit


def evaluate_circuit_claim(circuit: QuantumCircuit, claim: dict) -> bool:
    """
    Parse one whole-circuit claim and evaluate it.

    Args:
        circuit: The circuit to test.
        claim: The claim entry.

    Returns:
        bool: Whether the claim holds.
    """
    (parsed_claim,) = parse_claims(claims_response(claim), TOLERANCES)
    return parsed_claim.evaluate_circuit(circuit).passed


def test_implements_gate_claim_detects_a_missing_cnot() -> None:
    """
    The decomposition is a Toffoli; dropping one CNOT breaks the claim.
    """
    claim = {"kind": "implements_gate", "gate": "Toffoli"}
    assert evaluate_circuit_claim(toffoli_decomposition(), claim)
    broken = toffoli_decomposition()
    broken.data.pop(5)  # The second CX q[1] -> q[2].
    assert not evaluate_circuit_claim(broken, claim)


def test_qft_claims_tell_swaps_apart() -> None:
    """
    A QFT drawn without the final swaps matches qft_no_swaps, not qft.
    """
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cp(numpy.pi / 2, 1, 0)
    circuit.h(1)
    assert evaluate_circuit_claim(
        circuit, {"kind": "implements_gate", "gate": "qft_no_swaps"}
    )
    assert not evaluate_circuit_claim(
        circuit, {"kind": "implements_gate", "gate": "qft"}
    )
    circuit.swap(0, 1)
    assert evaluate_circuit_claim(
        circuit, {"kind": "implements_gate", "gate": "qft"}
    )


def test_equivalence_with_ancilla_in_zero() -> None:
    """
    CX through an ancilla equals a direct CX only when the ancilla starts
    in |0>.
    """
    via_ancilla = QuantumCircuit(3)
    via_ancilla.cx(0, 2)
    via_ancilla.cx(2, 1)
    via_ancilla.cx(0, 2)
    direct = "cx q[0], q[1];"  # Bare statements on the figure's wires.
    claim = {"kind": "equivalent_circuit", "qasm": direct}
    assert not evaluate_circuit_claim(via_ancilla, claim)
    assert evaluate_circuit_claim(
        via_ancilla, {**claim, "ancilla_zero": [2]}
    )


def check_claim(circuit: QuantumCircuit, claim: dict) -> bool:
    """
    Parse one claim and check it, simulating its input state if any.

    Args:
        circuit: The circuit to test.
        claim: The claim entry.

    Returns:
        bool: Whether the claim holds.
    """
    (parsed_claim,) = parse_claims(claims_response(claim), TOLERANCES)
    return parsed_claim.check(circuit).passed


def test_claims_with_input_states() -> None:
    """
    Truth-table rows use "input"; the Toffoli flips the target only for 11.
    """
    circuit = toffoli_decomposition()
    assert check_claim(circuit, {
        "kind": "probability_distribution",
        "input": "110",
        "probabilities": {"111": 1.0},
    })
    assert not check_claim(circuit, {
        "kind": "probability_distribution",
        "input": "100",
        "probabilities": {"101": 1.0},
    })
    assert check_claim(circuit, {
        "kind": "probability_distribution",
        "input_prep_qasm": "x q[0]; x q[1];",
        "probabilities": {"111": 1.0},
    })
    with pytest.raises(ResponseValidationError, match="cannot take an input"):
        parse_claims(claims_response(
            {"kind": "implements_gate", "gate": "ccx", "input": "110"}
        ), TOLERANCES)


def test_outcome_probability_and_post_selection() -> None:
    """
    A single stated probability is checked alone; post-selecting a flag
    qubit leaves the stated state on the others.
    """
    circuit = QuantumCircuit(3)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.x(2)
    assert evaluate_single_claim(circuit, {
        "kind": "outcome_probability",
        "outcome": "001",
        "probability": 0.5,
    })
    assert evaluate_single_claim(circuit, {
        "kind": "post_selected_state",
        "measured_qubits": [2],
        "outcome": "1",
        "probability": 1.0,
        "amplitudes": {"00": [0.7071, 0], "11": [0.7071, 0]},
    })
    assert not evaluate_single_claim(circuit, {
        "kind": "post_selected_state",
        "measured_qubits": [2],
        "outcome": "1",
        "amplitudes": {"01": 1, "10": 1},
    })

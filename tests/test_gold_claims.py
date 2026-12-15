"""
Tests for turning benchmark metadata into claims (requires Qiskit).
"""

from quscribe.components.verification.behavioral import (
    ClaimTolerances,
    PaperClaimsCheck,
    claims_from_payloads,
)
from quscribe.core.models import CheckStatus, GeneratedCode
from quscribe.core.qasm import load_qasm
from quscribe.evaluation.gold_claims import (
    gold_claim_payloads,
    measured_qubits,
)

REFERENCE = (
    'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[3] q;\nbit[2] c;\n'
    "x q[2];\nccx q[0], q[1], q[2];\n"
    "c[0] = measure q[2];\nc[1] = measure q[0];\n"
)
METADATA = {
    "figure_id": "toy",
    "caption": "Toffoli with the target prepared in |1>.",
    "expected_outcome": {"10": 1.0},
    "test_instances": [
        {
            "name": "both_controls",
            "prep": "x q[0]; x q[1];",
            "expected": {"01": 1.0},
        },
    ],
    "unitary_target": None,
}


def test_bits_follow_the_measurement_map() -> None:
    """
    c[0] reads q[2] and c[1] reads q[0], so claims list qubits [2, 0].
    """
    assert measured_qubits(REFERENCE) == [2, 0]


def test_gold_claims_pass_on_reference_and_fail_on_wrong_circuit() -> None:
    """
    Gold claims hold for the reference and catch a circuit without the CCX.
    """
    claims = claims_from_payloads(
        gold_claim_payloads(METADATA, REFERENCE), ClaimTolerances()
    )
    assert len(claims) == 2

    def status(qasm: str) -> CheckStatus:
        check = PaperClaimsCheck(
            claim_extractor=None,  # Not used: the claims are fixed.
            circuit_input=None,
            use_text_context=True,
            fixed_claims=claims,
        )
        circuit = load_qasm(qasm)
        return check.run(GeneratedCode("", circuit)).status

    assert status(REFERENCE) is CheckStatus.PASSED
    assert status(REFERENCE.replace("ccx q[0], q[1], q[2];\n", "")) is (
        CheckStatus.FAILED
    )


def test_claims_check_lists_every_claim_it_tested() -> None:
    """
    The claims check reports each claim and its simulated value as evidence
    (for people reading the result), passing or failing, while only the
    failures become discrepancies for repair.
    """
    claims = claims_from_payloads(
        gold_claim_payloads(METADATA, REFERENCE), ClaimTolerances()
    )
    check = PaperClaimsCheck(
        claim_extractor=None,
        circuit_input=None,
        use_text_context=True,
        fixed_claims=claims,
    )

    passed = check.run(GeneratedCode("", load_qasm(REFERENCE)))
    assert len(passed.evidence) == 2
    assert all(line.startswith("✓ holds:") for line in passed.evidence)
    assert passed.discrepancies == ()

    broken = REFERENCE.replace("ccx q[0], q[1], q[2];\n", "")
    failed = check.run(GeneratedCode("", load_qasm(broken)))
    assert len(failed.evidence) == 2
    assert any(line.startswith("✗ fails:") for line in failed.evidence)
    assert len(failed.discrepancies) == sum(
        line.startswith("✗ fails:") for line in failed.evidence
    )

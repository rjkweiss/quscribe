"""
Tests for the syntax fixes applied to model-written OpenQASM.
"""

import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from quscribe.core.qasm import load_model_qasm, parse_qasm_response
from quscribe.core.qasm_normalizer import normalize_qasm
from quscribe.errors import QasmParseError, ResponseValidationError

HEADER = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[3] q;\n'


def ghz_circuit() -> QuantumCircuit:
    """
    Build the 3-qubit GHZ circuit used as the expected result.

    Returns:
        QuantumCircuit: h on q[0], then cx q[0]->q[1] and q[1]->q[2].
    """
    circuit = QuantumCircuit(3)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.cx(1, 2)
    return circuit


@pytest.mark.parametrize(
    ("body", "expected_fix"),
    [
        ("H q[0];\nCX q[0], q[1];\nCX q[1], q[2];\n", "gate_names"),
        ("h q[0];\nCNOT q[0], q[1];\ncnot q[1], q[2];\n", "gate_names"),
        ("h(q[0]);\ncx(q[0], q[1]);\ncx(q[1], q[2]);\n", "call_style_gates"),
        ("h q[0]; CNOT q[0], q[1]; Cx q[1], q[2];\n", "gate_names"),
    ],
)
def test_common_slips_are_fixed(body: str, expected_fix: str) -> None:
    circuit, normalized = load_model_qasm(HEADER + body)

    assert expected_fix in normalized.fixes
    assert Operator(circuit).equiv(Operator(ghz_circuit()))


def test_openqasm2_declarations_and_measurements_are_rewritten() -> None:
    program = (
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c[2];\n'
        "h q[0];\ncx q[0], q[1];\nmeasure q[0] -> c[0];\n"
        "measure q[1] -> c[1];\n"
    )

    circuit, normalized = load_model_qasm(program)

    assert set(normalized.fixes) >= {
        "openqasm_version", "include_file", "qreg_creg", "arrow_measure"
    }
    assert circuit.num_qubits == 2
    assert circuit.count_ops()["measure"] == 2


def test_a_valid_program_is_not_changed() -> None:
    program = HEADER + "h q[0];\ncx q[0], q[1];\nrz(pi/4) q[2];\n"

    _, normalized = load_model_qasm(program)

    assert normalized.fixes == ()
    assert normalized.text == program


def test_angles_custom_gates_and_comments_are_left_alone() -> None:
    body = (
        "// H on the top wire\n"
        "gate U_f a, b { cx a, b; }\n"
        "rz(pi/2) q[0];\nU_f q[0], q[1];\n"
    )

    assert normalize_qasm(HEADER + body).fixes == ()


def test_parse_response_keeps_the_fixed_program_and_its_fixes() -> None:
    response = "```qasm\n" + HEADER + "H q[0];\nCX q[0], q[1];\n```"

    parsed = parse_qasm_response(response)

    assert parsed.qasm_fixes == ("gate_names",)
    assert "h q[0];" in parsed.qasm
    assert "H q[0];" not in parsed.qasm


def test_unfixable_programs_still_fail_with_a_hint() -> None:
    program = HEADER + "gate MAJ qubit[3] {\n  cx q[0], q[1];\n}\n"

    with pytest.raises(QasmParseError, match="names its qubit arguments"):
        load_model_qasm(program)

    with pytest.raises(ResponseValidationError, match="corrected program"):
        parse_qasm_response("```qasm\n" + program + "```")

"""
Tests for the round-8 fixes: idle box wires in redraws, prompt rules, and
saving the final transcription.
"""

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from quscribe.components.parser import PARSER_SYSTEM_PROMPT
from quscribe.components.verification.behavioral import CLAIMS_SYSTEM_PROMPT
from quscribe.components.verification.structural import trim_idle_box_wires
from quscribe.core.models import TrustLabel
from quscribe.evaluation.metrics import ItemEvaluation


def box_on_five_wires_using_four():
    contents = QuantumCircuit(5, name="SCS_5_3")
    contents.cx(3, 4)
    contents.cry(1.0, 4, 3)
    contents.ccx(1, 2, 4)
    circuit = QuantumCircuit(5)
    circuit.x([2, 3, 4])
    circuit.append(contents.to_gate(), range(5))
    circuit.h(0)
    return circuit


def test_idle_wires_are_trimmed_from_boxes():
    circuit = box_on_five_wires_using_four()
    trimmed = trim_idle_box_wires(circuit)
    box = next(i for i in trimmed.data if i.operation.name == "SCS_5_3")
    assert box.operation.num_qubits == 4
    assert [trimmed.find_bit(q).index for q in box.qubits] == [1, 2, 3, 4]
    assert Operator(trimmed).equiv(Operator(circuit))


def test_boxes_using_every_wire_and_plain_gates_are_unchanged():
    contents = QuantumCircuit(2, name="U_f")
    contents.cx(0, 1)
    circuit = QuantumCircuit(3)
    circuit.append(contents.to_gate(), [0, 2])
    circuit.ccx(0, 1, 2)
    trimmed = trim_idle_box_wires(circuit)
    assert [i.operation.name for i in trimmed.data] == ["U_f", "ccx"]
    assert trimmed.data[0].operation.num_qubits == 2


def test_prompt_rules_are_present():
    assert "symbol (such as φ" in PARSER_SYSTEM_PROMPT
    assert "takes no \"input\" field" in CLAIMS_SYSTEM_PROMPT
    assert "q[0] is the leftmost bit" in CLAIMS_SYSTEM_PROMPT


def test_item_evaluation_keeps_final_qasm():
    evaluation = ItemEvaluation(
        configuration_name="c", item_id="i", fidelity=1.0, is_correct=True,
        label=TrustLabel.VERIFIED, repair_iterations=0, model_calls=1,
        input_tokens=1, output_tokens=1, latency_seconds=1.0, cost_usd=None,
        error_message=None, final_qasm="OPENQASM 3.0;",
    )
    assert evaluation.final_qasm == "OPENQASM 3.0;"

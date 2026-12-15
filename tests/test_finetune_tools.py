"""
Tests for the fine-tuning tools in tools/finetune (no model needed).
"""

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

from quscribe.components.figure_context import NO_TEXT_CONTEXT_NOTE
from quscribe.core.circuit_analysis import unitary_fidelity
from quscribe.core.qasm import parse_qasm_response
from quscribe.errors import UnderspecifiedCircuitError
from quscribe.evaluation.synthetic import RandomCircuitGenerator

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "finetune"


def load_tool(name):
    """
    Import a script from tools/finetune as a module.
    """
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


data = load_tool("make_training_data")
train = load_tool("train_mlx")
quick = load_tool("quick_eval")


def generator_options(**overrides):
    """
    Default make_training_data options, small and fast.
    """
    options = {
        "min_qubits": 2, "max_qubits": 4, "min_gates": 3, "max_gates": 8,
        "measurement_probability": 0.5, "opaque_box_fraction": 0.2,
        "box_fraction": 0.3, "caption_fraction": 0.2, "scan_fraction": 0.3,
        "independent_fraction": 0.3, "max_image_side": 512,
        "visible_box_fraction": 0.2, "ancilla_fraction": 0.3,
        "idle_wire_fraction": 0.1, "wire_label_fraction": 0.5,
        "paper_text_fraction": 0.3, "standard_box_fraction": 0.15,
    }
    options.update(overrides)
    return argparse.Namespace(**options)


@pytest.mark.parametrize("angle, text", [
    (3.141592653589793, "pi"),
    (-1.5707963267948966, "-pi/2"),
    (2.356194490192345, "3*pi/4"),
    (0.39269908169872414, "pi/8"),
    (0.0, "0"),
])
def test_angle_text(angle, text):
    assert data.angle_text(angle) == text


def test_canonical_qasm_round_trips_without_fixes():
    rng = random.Random(3)
    for _ in range(60):
        circuit = RandomCircuitGenerator(
            rng, data.TRAINING_GATE_TEMPLATES
        ).generate(rng.randint(2, 5), rng.randint(3, 12), False)
        if rng.random() < 0.5:
            circuit, _, _ = data.insert_box(circuit, rng, defined=True)
        if rng.random() < 0.5:
            data.add_measurements(circuit, rng)
        qasm = data.canonical_qasm(circuit)
        parsed = parse_qasm_response(f"```qasm\n{qasm}```")
        assert parsed.qasm_fixes == ()
        bare = circuit.remove_final_measurements(inplace=False)
        loaded = parsed.circuit.remove_final_measurements(inplace=False)
        assert unitary_fidelity(loaded, bare) > 0.999999


def test_measurements_come_last():
    rng = random.Random(5)
    circuit = RandomCircuitGenerator(
        rng, data.TRAINING_GATE_TEMPLATES
    ).generate(4, 10, False)
    data.add_measurements(circuit, rng)
    lines = data.canonical_qasm(circuit).strip().splitlines()
    first_measure = next(
        index for index, line in enumerate(lines) if "measure" in line
    )
    assert all("measure" in line for line in lines[first_measure:])


def test_examples_cover_all_kinds(tmp_path):
    rng = random.Random(11)
    kinds = {}
    for index in range(60):
        row, summary = data.make_example(
            index, rng, generator_options(), {}, tmp_path
        )
        kinds.setdefault(summary["kind"], row)
        assert (tmp_path / Path(row["images"][0]).name).exists()
        assert [m["role"] for m in row["messages"]] == [
            "system", "user", "assistant"
        ]
    assert set(kinds) == {
        "circuit", "ancilla", "visible_box",
        "defined_box", "opaque_box", "standard_box",
    }

    with pytest.raises(UnderspecifiedCircuitError):
        parse_qasm_response(kinds["opaque_box"]["messages"][2]["content"])
    assert kinds["opaque_box"]["messages"][1]["content"].endswith(
        NO_TEXT_CONTEXT_NOTE
    )

    defined = kinds["defined_box"]["messages"]
    assert "gate " in defined[2]["content"]
    parse_qasm_response(defined[2]["content"])
    assert "gate " in kinds["visible_box"]["messages"][2]["content"]


def test_benchmark_equivalent_circuits_are_skipped(tmp_path):
    rng = random.Random(2)
    probe = random.Random(2)
    circuit = RandomCircuitGenerator(
        probe, data.TRAINING_GATE_TEMPLATES
    ).generate(probe.randint(2, 4), probe.randint(3, 8), False)
    references = {circuit.num_qubits: [circuit]}
    assert data.make_example(
        0, rng, generator_options(), references, tmp_path
    ) is None


def write_rows(tmp_path, count=12):
    images = tmp_path / "images"
    images.mkdir()
    rng = random.Random(7)
    rows = [
        data.make_example(i, rng, generator_options(), {}, images)[0]
        for i in range(count)
    ]
    path = tmp_path / "validation.jsonl"
    data.write_jsonl(rows, path)
    return path, rows


def test_quick_eval_scores_perfect_replies(tmp_path):
    path, rows = write_rows(tmp_path)
    answers = {
        str(tmp_path / row["images"][0]): row["messages"][2]["content"]
        for row in rows
    }
    cases = quick.load_cases(path, include_text=False)
    outcomes = quick.evaluate(
        cases, lambda system, user, image: answers[str(image)]
    )
    summary = quick.summarize(outcomes)["validation.jsonl"]
    assert summary["accuracy"] == 1.0
    assert summary["wrong"] == summary["invalid"] == 0


def test_quick_eval_outcomes():
    case = quick.EvalCase(
        case_id="bell", image_path=Path("x.png"), user_text="",
        reference_qasm=(
            'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\n'
            "bit[2] c;\nh q[0];\ncx q[0], q[1];\n"
            "c[0] = measure q[0];\nc[1] = measure q[1];\n"
        ),
        expects_abstention=False, source="s",
    )
    right = f"```qasm\n{case.reference_qasm}```"
    assert quick.score_reply(case, right, 1.0).outcome == "correct"

    swapped = right.replace("c[0] = measure q[0];\nc[1] = measure q[1];",
                            "c[0] = measure q[1];\nc[1] = measure q[0];")
    outcome = quick.score_reply(case, swapped, 1.0)
    assert outcome.outcome == "wrong" and not outcome.measurements_match

    assert quick.score_reply(case, "no code", 1.0).outcome == "invalid"
    shouted = right.replace("cx q[0], q[1]", "CNOT q[0], q[1]")
    fixed = quick.score_reply(case, shouted, 1.0)
    assert fixed.outcome == "correct" and fixed.qasm_fixes

    abstain = "UNDERSPECIFIED: the box U_f is not defined."
    assert quick.score_reply(case, abstain, 1.0).outcome == "abstained"
    needs_text = quick.EvalCase(**{
        **case.__dict__, "expects_abstention": True
    })
    assert quick.score_reply(needs_text, right, 1.0).outcome == "wrong"
    summary = quick.summarize([quick.score_reply(needs_text, abstain, 1.0)])
    assert summary["s"]["accuracy"] == 1.0


def test_load_cases_reads_manifests(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({
        "item_id": "a", "image_path": "a.png",
        "reference_qasm": 'OPENQASM 3.0;\nqubit[1] q;\n',
        "caption": "Fig. 1", "requires_text": True,
    }) + "\n", encoding="utf-8")
    (tmp_path / "a.png").write_bytes(_tiny_png())
    without_text = quick.load_cases(manifest, include_text=False)[0]
    with_text = quick.load_cases(manifest, include_text=True)[0]
    assert without_text.expects_abstention
    assert without_text.user_text.endswith(NO_TEXT_CONTEXT_NOTE)
    assert not with_text.expects_abstention
    assert "Fig. 1" in with_text.user_text


def _tiny_png():
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "white").save(buffer, "PNG")
    return buffer.getvalue()


def test_train_command_line():
    flags = train.command_line({
        "lora_rank": 16, "grad_checkpoint": True, "compile": False,
        "dataset_config": {"chat_template_kwargs": {"enable_thinking": False}},
    })
    assert flags == [
        "--lora-rank", "16", "--grad-checkpoint", "--dataset-config",
        '{"chat_template_kwargs": {"enable_thinking": false}}',
    ]


def make_snapshot(run, name, with_state=True):
    folder = run / "snapshots" / name
    folder.mkdir(parents=True)
    (folder / train.WEIGHTS_FILE).write_bytes(b"w")
    if with_state:
        (folder / train.STATE_FILE).write_bytes(b"s")


def test_sessions_resume_from_newest_complete_snapshot(tmp_path):
    options = {"model": "m", "data": "d"}
    first = train.session_command(tmp_path, options, 30, 12)
    assert "--resume-state" not in first
    assert first[first.index("--max-minutes") + 1] == "30"

    make_snapshot(tmp_path, "iter_00040")
    make_snapshot(tmp_path, "iter_00120")
    make_snapshot(tmp_path, "iter_00200", with_state=False)
    later = train.session_command(tmp_path, options, 30, 12)
    state = Path(later[later.index("--resume-state") + 1])
    assert state.parent.name == "iter_00120"


def test_take_snapshot_and_status(tmp_path):
    adapters = tmp_path / "adapters"
    adapters.mkdir()
    for name in (train.WEIGHTS_FILE, train.ADAPTER_CONFIG_FILE,
                 train.STATE_FILE):
        (adapters / name).write_text(name)
    events = [
        {"event": "start", "iters": 400},
        {"event": "train", "iteration": 10, "train_loss": 1.25,
         "tokens_per_second": 300, "peak_memory": 9.1},
        {"event": "validation", "iteration": 10, "val_loss": 1.5},
        {"event": "capped", "iteration": 10},
    ]
    (tmp_path / train.PROGRESS_FILE).write_text(
        "\n".join(json.dumps(event) for event in events) + "\n"
    )
    saved = train.take_snapshot(tmp_path, "iter_00010", with_state=True)
    assert (saved / train.STATE_FILE).exists()
    status = train.describe_status(tmp_path)
    assert "10 of 400" in status and "finished:   no" in status
    assert not train.is_finished(train.read_events(tmp_path))
    assert train.is_finished(events + [{"event": "end"}])


def test_parallel_evaluation_keeps_case_order(tmp_path):
    path, rows = write_rows(tmp_path)
    answers = {
        str(tmp_path / row["images"][0]): row["messages"][2]["content"]
        for row in rows
    }
    cases = quick.load_cases(path, include_text=False)
    outcomes = quick.evaluate(
        cases, lambda system, user, image: answers[str(image)], workers=4
    )
    assert [o.case_id for o in outcomes] == [c.case_id for c in cases]
    assert all(o.outcome in ("correct", "abstained") for o in outcomes)


def test_server_generator_sends_the_pipeline_request_shape(tmp_path):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["Content-Length"])
            seen.append(json.loads(self.rfile.read(length)))
            body = json.dumps({
                "id": "x", "object": "chat.completion", "created": 0,
                "model": "m", "choices": [{
                    "index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "reply"},
                }],
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    image = tmp_path / "figure.png"
    image.write_bytes(_tiny_png())
    try:
        call = quick.server_generator(
            f"http://127.0.0.1:{server.server_port}/v1", "qwen-lora", 99
        )
        assert call("system text", "user text", image) == "reply"
    finally:
        server.shutdown()
    request = seen[0]
    assert request["model"] == "qwen-lora"
    assert request["reasoning_effort"] == "none"
    assert request["temperature"] == 0.0 and request["max_tokens"] == 99
    system, user = request["messages"]
    assert system == {"role": "system", "content": "system text"}
    assert [part["type"] for part in user["content"]] == ["text", "image_url"]
    assert user["content"][1]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )


def test_wire_labels_do_not_change_the_answer():
    rng = random.Random(9)
    for _ in range(30):
        circuit = RandomCircuitGenerator(
            rng, data.TRAINING_GATE_TEMPLATES
        ).generate(rng.randint(2, 6), rng.randint(3, 12), False)
        data.add_measurements(circuit, rng)
        labelled = data.with_wire_labels(circuit, rng)
        assert labelled.num_qubits == circuit.num_qubits
        assert data.canonical_qasm(labelled) == data.canonical_qasm(circuit)


def test_ancilla_and_idle_wires_widen_the_circuit():
    rng = random.Random(4)
    circuit = RandomCircuitGenerator(
        rng, data.TRAINING_GATE_TEMPLATES
    ).generate(3, 6, False)
    widened = data.add_ancilla(circuit, rng)
    assert widened.num_qubits == 4
    assert any(3 in [widened.find_bit(q).index for q in i.qubits]
               for i in widened.data if i.operation.num_qubits > 1)
    idle = data.add_idle_wire(circuit, rng)
    used = {idle.find_bit(q).index for i in idle.data for q in i.qubits}
    assert idle.num_qubits == 4 and len(used) <= 3
    for candidate in (widened, idle):
        qasm = data.canonical_qasm(candidate)
        parsed = parse_qasm_response(f"```qasm\n{qasm}```")
        assert parsed.circuit.num_qubits == 4
        assert unitary_fidelity(parsed.circuit, candidate) > 0.999999


def test_multi_controlled_x_is_written_with_ctrl_modifier():
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import C3XGate

    circuit = QuantumCircuit(5)
    circuit.append(C3XGate(), [0, 2, 3, 4])
    qasm = data.canonical_qasm(circuit)
    assert "ctrl(3) @ x q[0], q[2], q[3], q[4];" in qasm
    assert "gate mcx" not in qasm
    parsed = parse_qasm_response(f"```qasm\n{qasm}```")
    assert parsed.qasm_fixes == ()
    assert unitary_fidelity(parsed.circuit, circuit) > 0.999999


def test_paper_text_reaches_the_prompt(tmp_path):
    rng = random.Random(1)
    options = generator_options(paper_text_fraction=1.0, opaque_box_fraction=0)
    row, summary = data.make_example(0, rng, options, {}, tmp_path)
    assert summary["paper_text"]
    assert "Relevant passages from the paper:" in row["messages"][1]["content"]


def test_angles_that_are_not_pi_fractions_are_written_as_decimals():
    import math

    assert data.angle_text(2 * math.acos(math.sqrt(1 / 3))) == "1.910633"
    assert data.angle_text(math.pi / 4) == "pi/4"


def test_standard_blocks_declare_their_textbook_contents():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    rng = random.Random(0)
    seen = {}
    for _ in range(200):
        block = data.standard_block(rng, 4)
        seen.setdefault((block.name, block.num_qubits), block)
    assert {name for name, _ in seen} == {
        "QFT", "QFT_dagger", "Toffoli", "Fredkin", "CCZ", "Diffusion",
        "H_all", "X_all", "exp_X", "exp_Y", "exp_Z",
    }
    qft = seen[("QFT", 3)]
    assert qft.label == "QFT"
    assert Operator(qft).equiv(Operator(data.textbook_qft(3)))
    circuit = QuantumCircuit(4)
    circuit.append(seen[("QFT_dagger", 3)], [1, 2, 3])
    qasm = data.canonical_qasm(circuit)
    assert qasm.splitlines()[2].startswith("gate QFT_dagger a, b, c {")
    parsed = parse_qasm_response(f"```qasm\n{qasm}```")
    assert unitary_fidelity(parsed.circuit, circuit) > 0.999999


def test_box_definitions_come_in_several_wordings():
    import math

    rng = random.Random(5)
    texts = {}
    for _ in range(80):
        box, label, text = data.defined_box(rng, 3)
        texts.setdefault(text.split(" ")[1], (box, label, text))
        if "arccos" in text:
            family = (box, label, text)
    assert any("rotation about" in t for _, _, t in texts.values())
    assert any("[[" in t for _, _, t in texts.values())
    box, label, text = family
    assert "(" in label and box.name == label.split("(")[0]
    fraction = label[label.index("(") + 1:-1]
    numerator, denominator = (int(x) for x in fraction.split("/"))
    angle = box.definition.data[0].operation.params[0]
    assert math.isclose(
        float(angle), 2 * math.acos(math.sqrt(numerator / denominator))
    )


def test_tensor_powers_and_pauli_exponentials():
    import math

    from qiskit import QuantumCircuit
    from qiskit.circuit.library import RZGate
    from qiskit.quantum_info import Operator

    rng = random.Random(3)
    name, label, contents = data.tensor_power(rng, 3)
    assert label in (
        rf"${name[0]}^{{\otimes 3}}$", rf"${name[0]}^{{\otimes n}}$"
    )
    expected = QuantumCircuit(3)
    getattr(expected, name[0].lower())([0, 1, 2])
    assert Operator(contents).equiv(Operator(expected))
    labels = set()
    for _ in range(60):
        name, label, contents = data.pauli_exponential(rng)
        labels.add(label)
        if name == "exp_Z":
            theta = contents.data[0].operation.params[0]
            # e^{-iθZ} is rz(2θ): check against the matrix exponential
            sign = -1 if label.startswith("$e^{-i") else 1
            phi = float(theta) * -sign / 2
            exact = [[math.e ** complex(0, sign * phi), 0],
                     [0, math.e ** complex(0, -sign * phi)]]
            assert Operator(RZGate(float(theta))).equiv(Operator(exact))
    assert any(label.startswith("$e^{-i") for label in labels)
    assert any(label.startswith("$e^{i") for label in labels)


def test_inverse_boxes_undo_their_box():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    rng = random.Random(2)
    made = 0
    for _ in range(60):
        box, label, _ = data.defined_box(rng, 3)
        if "(" in label:
            continue
        inverse = data.inverse_box(box, label, rng)
        if inverse is None:
            assert any(i.operation.name == "sx" for i in box.definition.data)
            continue
        made += 1
        assert inverse.label in (
            rf"${label}^{{\dagger}}$", rf"${label}^{{-1}}$"
        )
        assert inverse.name in (f"{box.name}_dagger", f"{box.name}_inv")
        circuit = QuantumCircuit(box.num_qubits)
        circuit.append(box, range(box.num_qubits))
        circuit.append(inverse, range(box.num_qubits))
        assert Operator(circuit).equiv(
            Operator(QuantumCircuit(box.num_qubits))
        )
        qasm = data.canonical_qasm(circuit)
        parsed = parse_qasm_response(f"```qasm\n{qasm}```")
        assert unitary_fidelity(parsed.circuit, circuit) > 0.999999
    assert made > 5


def test_inverse_box_goes_after_its_box():
    from qiskit import QuantumCircuit

    rng = random.Random(4)
    for _ in range(20):
        circuit = QuantumCircuit(3)
        circuit.h(0)
        circuit.cx(0, 1)
        box = QuantumCircuit(1, name="V").to_gate(label="V")
        circuit = data.place_gate(circuit, box, rng)
        inverse = QuantumCircuit(1, name="V_dagger").to_gate(label="V")
        circuit = data.place_gate(circuit, inverse, rng, after=box)
        names = [i.operation.name for i in circuit.data]
        assert names.index("V") < names.index("V_dagger")


@pytest.mark.parametrize("label, plain", [
    (r"$e^{-i\pi/8\,Y}$", "exp(-iπ/8 Y)"),
    (r"$e^{i\pi/4\,Z}$", "exp(iπ/4 Z)"),
    (r"$H^{\otimes n}$", "H^⊗n"),
    (r"$X^{\otimes 3}$", "X^⊗3"),
    (r"$U_f^{\dagger}$", "U_f†"),
    (r"$V^{-1}$", "V^-1"),
])
def test_plain_labels_for_the_text_style(label, plain):
    assert data.plain_label(label) == plain

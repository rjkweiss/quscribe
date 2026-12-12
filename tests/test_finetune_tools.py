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
    for index in range(40):
        row, summary = data.make_example(
            index, rng, generator_options(), {}, tmp_path
        )
        kinds.setdefault(summary["kind"], row)
        assert (tmp_path / Path(row["images"][0]).name).exists()
        assert [m["role"] for m in row["messages"]] == [
            "system", "user", "assistant"
        ]
    assert set(kinds) == {"circuit", "defined_box", "opaque_box"}

    with pytest.raises(UnderspecifiedCircuitError):
        parse_qasm_response(kinds["opaque_box"]["messages"][2]["content"])
    assert kinds["opaque_box"]["messages"][1]["content"].endswith(
        NO_TEXT_CONTEXT_NOTE
    )

    defined = kinds["defined_box"]["messages"]
    assert "Figure caption:" in defined[1]["content"]
    assert "gate " in defined[2]["content"]
    parse_qasm_response(defined[2]["content"])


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

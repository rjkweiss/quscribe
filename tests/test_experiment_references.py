"""
Tests that bad reference circuits stop an evaluation before any model call.
"""

from pathlib import Path

import pytest

from quscribe.errors import InvalidInputError
from quscribe.evaluation.dataset import BenchmarkItem
from quscribe.evaluation.experiment import ExperimentRunner, load_references

GOOD_QASM = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nh q[0];\n'
SYMBOLIC_QASM = (
    'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\np(PHI) q[0];\n'
)


def make_item(item_id, qasm):
    return BenchmarkItem(
        item_id=item_id, image_path=Path("unused.png"), reference_qasm=qasm
    )


def test_load_references_returns_circuits_by_id():
    references = load_references([make_item("a", GOOD_QASM)])
    assert references["a"].num_qubits == 1


def test_bad_references_are_all_listed():
    items = [
        make_item("good", GOOD_QASM),
        make_item("coles2018_fig42", SYMBOLIC_QASM),
        make_item("broken", "not qasm"),
    ]
    with pytest.raises(InvalidInputError) as raised:
        load_references(items)
    message = str(raised.value)
    assert "coles2018_fig42" in message and "broken" in message
    assert "good:" not in message


def test_run_fails_before_building_any_pipeline():
    # No settings: the run must fail on the reference before using them.
    runner = ExperimentRunner(base_settings=None)
    with pytest.raises(InvalidInputError):
        runner.run([make_item("coles2018_fig42", SYMBOLIC_QASM)], [object()])

"""Validate the real-figure benchmark before every evaluation run.

Checks, for each data/real/metadata/*.json:
- required fields exist and no "TODO" is left
- the image exists and the reference QASM parses, with the stated qubit count
- every expected outcome (default and each test instance) is reproduced by the reference
- an expected outcome is backed by a quoted sentence from the paper

Usage: python tools/realset/validate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from qscribe.circuits import load_qasm, outcome_distribution
from qscribe.utils import total_variation_distance

DATA = Path(__file__).resolve().parents[2] / "data" / "real"
REQUIRED = ["figure_id", "caption", "source", "license", "image_redistributable", "category",
            "num_qubits", "wire_mapping", "reference_qasm", "annotator", "date", "review_status"]


def with_prep(reference, prep: str):
    """Prepend input-state preparation gates (e.g. 'x q[2];') to a reference circuit."""
    if not prep.strip():
        return reference
    prep_circuit = load_qasm(f"qubit[{reference.num_qubits}] q;\n{prep}")
    full = reference.copy_empty_like()
    full.compose(prep_circuit, qubits=range(reference.num_qubits), inplace=True)
    full.compose(reference, inplace=True)
    return full


def has_todo(value) -> bool:
    if isinstance(value, str):
        return value.startswith("TODO")
    if isinstance(value, dict):
        return any(has_todo(v) for v in value.values())
    if isinstance(value, list):
        return any(has_todo(v) for v in value)
    return False


def main() -> int:
    problems = 0
    items = sorted((DATA / "metadata").glob("*.json"))
    if not items:
        print("No items in data/real/metadata yet.")
        return 0

    def bad(fid, msg):
        nonlocal problems
        problems += 1
        print(f"✗ {fid}: {msg}")

    for path in items:
        meta = json.loads(path.read_text())
        fid = meta.get("figure_id", path.stem)
        missing = [k for k in REQUIRED if k not in meta]
        if missing:
            bad(fid, f"missing fields {missing}")
        todos = [k for k, v in meta.items() if has_todo(v)]
        if todos:
            bad(fid, f"TODO left in {todos}")
        if not (DATA / "images" / f"{fid}.png").exists():
            bad(fid, "image missing")
        try:
            reference = load_qasm((DATA / meta["reference_qasm"]).read_text())
        except Exception as exc:  # noqa: BLE001
            bad(fid, f"reference does not parse: {exc}")
            continue
        if reference.num_qubits != meta.get("num_qubits"):
            bad(fid, f"num_qubits {meta.get('num_qubits')} but reference has {reference.num_qubits}")
        if meta.get("expected_outcome") and not meta.get("claims_source_text"):
            bad(fid, "expected_outcome has no claims_source_text (claims must come from the paper)")

        instances = list(meta.get("test_instances") or [])
        if meta.get("expected_outcome"):
            instances.insert(0, {"name": "default", "prep": "", "expected": meta["expected_outcome"]})
        for inst in instances:
            got = outcome_distribution(with_prep(reference, inst.get("prep", "")))
            tvd = total_variation_distance(got, inst["expected"])
            if tvd > 1e-6:
                bad(fid, f"[{inst['name']}] reference gives {got}, metadata expects {inst['expected']}")
            else:
                print(f"✓ {fid} [{inst['name']}]")
        if not instances:
            print(f"· {fid}: structure only (no behavioral claim in the paper)")
    print(f"\n{len(items)} item(s), {problems} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

"""Move a reviewed harvest candidate into the benchmark (data/real/).

Only promote a candidate after you have compared figure.png with draft.qasm (and draft_render.png
if it exists) gate by gate. Promoting copies the image and reference, and writes a metadata file
with the fields you still need to fill in marked "TODO".

Usage:
    python tools/realset/promote.py data/real/candidates/2405.08810_c3 --annotator JKW
    python tools/realset/promote.py data/real/candidates/2405.08810_c3 --figure-id javadi2024_fig5
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REAL = ROOT / "data" / "real"


def default_figure_id(meta: dict) -> str:
    first_author = (meta.get("authors") or ["unknown"])[0].split()[-1].lower()
    first_author = re.sub(r"[^a-z]", "", first_author) or "unknown"
    year = (meta.get("published") or "0000")[:4]
    suffix = meta["candidate_id"].rsplit("_", 1)[-1]  # c1, c2, ...
    return f"{first_author}{year}_{suffix}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidate_dir")
    ap.add_argument("--figure-id", help="defaults to <firstauthor><year>_c<k>")
    ap.add_argument("--annotator", default="TODO")
    args = ap.parse_args(argv)

    cdir = Path(args.candidate_dir)
    meta = json.loads((cdir / "candidate.json").read_text())
    if not meta.get("fully_parsed"):
        print("This candidate has unsupported parts. Edit draft.qasm by hand into standard gates first, "
              "then set \"fully_parsed\": true in candidate.json.")
        return 1
    if not (cdir / "figure.png").exists():
        print("No figure.png: the render failed. Crop the figure from the PDF manually and save it as figure.png.")
        return 1

    fid = args.figure_id or default_figure_id(meta)
    for sub in ("images", "qasm", "metadata"):
        (REAL / sub).mkdir(parents=True, exist_ok=True)
    if (REAL / "metadata" / f"{fid}.json").exists():
        print(f"{fid} already exists in data/real; pass a different --figure-id.")
        return 1

    qasm = (cdir / "draft.qasm").read_text()
    qasm = qasm.replace("// DRAFT converted from LaTeX; verify against the rendered figure.\n",
                        f"// {meta['title']} (arXiv:{meta['arxiv_id']}), circuit {meta['candidate_id']}\n"
                        f"// Reviewed against the rendered figure by {args.annotator} on {date.today()}\n")
    shutil.copy(cdir / "figure.png", REAL / "images" / f"{fid}.png")
    (REAL / "qasm" / f"{fid}.qasm").write_text(qasm)

    n = meta["num_qubits"]
    record = {
        "figure_id": fid,
        "title": "TODO: one-line description of what the circuit does",
        "caption": meta.get("caption"),
        "context_excerpt": "TODO: paste the paragraph(s) of the paper that describe this figure",
        "source": {"arxiv_id": meta["arxiv_id"], "version": meta.get("version"), "abs_url": meta.get("abs_url"),
                   "title": meta["title"], "authors": meta.get("authors"), "published": meta.get("published"),
                   "figure_label": meta.get("label"), "tex_file": meta.get("tex_file")},
        "license": "TODO: copy from the arXiv abstract page ('view license')",
        "image_redistributable": False,
        "image_origin": "rerendered_from_author_latex",
        "drawing_style": meta.get("latex_kind"),
        "category": "core",
        "instantiation": None,
        "num_qubits": n,
        "wire_mapping": {f"q[{i}]": ("top wire" if i == 0 else f"wire {i + 1} from top") for i in range(n)},
        "input_states": {},
        "notation_notes": "",
        "reference_qasm": f"qasm/{fid}.qasm",
        "expected_outcome": None,
        "unitary_target": None,
        "test_instances": [],
        "claims_source_text": "TODO: the exact sentence(s) the expected outcome comes from, or null if the paper states none",
        "weak_default_claim": None,
        "likely_memorized": None,
        "annotator": args.annotator,
        "date": str(date.today()),
        "review_status": "structure_verified",
    }
    (REAL / "metadata" / f"{fid}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
    meta["status"] = f"promoted as {fid}"
    (cdir / "candidate.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"Promoted {cdir.name} -> data/real as {fid}. Fill in the TODO fields in metadata/{fid}.json, "
          "then run: python tools/realset/validate.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())

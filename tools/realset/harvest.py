"""Harvest candidate benchmark figures from arXiv LaTeX sources.

For each paper: download its source, find circuits drawn with quantikz or Qcircuit, re-render each
one to PNG from the authors' own LaTeX, and convert it to a DRAFT OpenQASM 3 reference.
Every candidate still needs human review (see data/real/README.md) before it enters the benchmark.

Usage (from the repo root):
    # recent quant-ph papers that mention circuits (good for the memorization-free subset)
    python tools/realset/harvest.py --query 'cat:quant-ph AND abs:circuit' --max-papers 40

    # specific papers, e.g. from your tracker
    python tools/realset/harvest.py --ids 2405.08810 quant-ph/0205095 1804.03719

Needs a LaTeX engine: `brew install tectonic` (recommended) or a TeX Live install with pdflatex.
For PNG conversion: `uv pip install pymupdf` (or have `pdftoppm` from poppler).

Downloads are treated as untrusted: archives are read in memory (nothing is extracted to disk),
and LaTeX runs in a temporary folder with shell escape disabled.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from latex_circuits import (  # noqa: E402
    collect_simple_macros, expand_simple_macros, find_circuits, grid_to_circuit,
)

ROOT = Path(__file__).resolve().parents[2]
API = "https://export.arxiv.org/api/query"
EPRINT = "https://export.arxiv.org/e-print/{id}"
USER_AGENT = "qscribe-benchmark-harvester/0.1 (research; contact: see repo)"
ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
DELAY_S = 3.0  # arXiv asks automated clients to wait ~3 s between requests
MAX_SOURCE_BYTES = 50 * 1024 * 1024

# --------------------------------------------------------------------------- arXiv access


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read(MAX_SOURCE_BYTES + 1)
    if len(data) > MAX_SOURCE_BYTES:
        raise ValueError("source archive too large")
    return data


def search(query: str | None = None, ids: list[str] | None = None, max_results: int = 20,
           start: int = 0) -> list[dict]:
    params = {"start": start, "max_results": max_results}
    if ids:
        params["id_list"] = ",".join(ids)
    else:
        params.update(search_query=query, sortBy="submittedDate", sortOrder="descending")
    root = ET.fromstring(_get(f"{API}?{urllib.parse.urlencode(params)}"))
    papers = []
    for entry in root.findall("a:entry", ATOM):
        abs_url = entry.findtext("a:id", default="", namespaces=ATOM).strip()
        m = re.search(r"abs/(.+?)(v\d+)?$", abs_url)
        if not m:
            continue
        papers.append({
            "arxiv_id": m.group(1),
            "version": m.group(2) or "",
            "abs_url": abs_url,
            "title": " ".join(entry.findtext("a:title", default="", namespaces=ATOM).split()),
            "authors": [a.findtext("a:name", default="", namespaces=ATOM) for a in entry.findall("a:author", ATOM)],
            "published": entry.findtext("a:published", default="", namespaces=ATOM)[:10],
        })
    return papers


def read_tex_files(blob: bytes) -> dict[str, str]:
    """Return {filename: text} for every .tex file in an arXiv e-print, without touching disk."""
    if blob[:4] == b"%PDF":
        return {}  # PDF-only submission: no LaTeX source
    if blob[:2] == b"\x1f\x8b":
        blob = gzip.decompress(blob)
    try:
        with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
            out = {}
            for member in tar.getmembers():
                if member.isfile() and member.name.lower().endswith(".tex") and member.size < 5_000_000:
                    f = tar.extractfile(member)
                    if f:
                        out[member.name] = f.read().decode("utf-8", errors="replace")
            return out
    except tarfile.TarError:
        text = blob.decode("utf-8", errors="replace")
        return {"main.tex": text} if "\\begin" in text else {}


# --------------------------------------------------------------------------- rendering

MACRO_LINE = re.compile(r"^\s*\\(newcommand|renewcommand|providecommand|def|DeclareMathOperator)\b.*$", re.M)
PREAMBLE = {
    "quantikz": r"\usepackage{tikz}\usepackage{quantikz}",
    "qcircuit": r"\usepackage[braket,qm]{qcircuit}",
}
TEMPLATE = r"""\documentclass[border={%(left)s 6pt 6pt 6pt}]{standalone}
\usepackage{amsmath,amssymb}
%(packages)s
\providecommand{\ket}[1]{\left|#1\right\rangle}
\providecommand{\bra}[1]{\left\langle#1\right|}
%(macros)s
\begin{document}
%(body)s
\end{document}
"""


def paper_macros(tex_files: dict[str, str]) -> str:
    lines = []
    for text in tex_files.values():
        for m in MACRO_LINE.finditer(text):
            line = m.group(0).strip()
            if line.count("{") == line.count("}") and not re.search(r"\\(ket|bra)\b", line[:40]):
                lines.append(line)
    return "\n".join(dict.fromkeys(lines))  # dedupe, keep order


def latex_engine() -> list[str] | None:
    if shutil.which("tectonic"):
        return ["tectonic", "--chatter", "minimal"]
    if shutil.which("pdflatex"):
        return ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-no-shell-escape"]
    return None


def render(snippet: str, kind: str, macros: str, out_png: Path) -> tuple[bool, str]:
    engine = latex_engine()
    if engine is None:
        return False, "no LaTeX engine (install tectonic: brew install tectonic)"
    last_error = ""
    for use_macros in (True, False):
        doc = TEMPLATE % {"left": "48pt" if kind == "qcircuit" else "6pt", "packages": PREAMBLE[kind], "macros": macros if use_macros else "",
                          "body": snippet}
        with tempfile.TemporaryDirectory() as tmp:
            tex = Path(tmp) / "fig.tex"
            tex.write_text(doc)
            cmd = engine + ([str(tex), "--outdir", tmp] if engine[0] == "tectonic"
                            else [f"-output-directory={tmp}", str(tex)])
            try:
                proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=120)
            except subprocess.TimeoutExpired:
                last_error = "LaTeX timed out"
                continue
            pdf = Path(tmp) / "fig.pdf"
            if proc.returncode == 0 and pdf.exists():
                ok, msg = pdf_to_png(pdf, out_png)
                if ok:
                    (out_png.parent / "render.tex").write_text(doc)
                return ok, msg
            last_error = (proc.stdout + proc.stderr)[-600:]
    return False, f"LaTeX failed: {last_error}"


def pdf_to_png(pdf: Path, out_png: Path, dpi: int = 300) -> tuple[bool, str]:
    try:
        import fitz  # pymupdf

        with fitz.open(pdf) as doc:
            doc[0].get_pixmap(dpi=dpi).save(out_png)
        return True, "ok"
    except ImportError:
        pass
    if shutil.which("pdftoppm"):
        stem = out_png.with_suffix("")
        subprocess.run(["pdftoppm", "-r", str(dpi), "-png", "-singlefile", str(pdf), str(stem)],
                       check=True, capture_output=True)
        return True, "ok"
    return False, "no PDF-to-PNG converter (uv pip install pymupdf)"


def render_draft(qasm: str, out_png: Path) -> None:
    """Optional: draw the draft QASM with Qiskit, for side-by-side review."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        from qscribe.circuits import load_qasm

        fig = load_qasm(qasm).draw("mpl")
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
    except Exception:  # noqa: BLE001 - review aid only
        pass


# --------------------------------------------------------------------------- main flow


def safe_id(arxiv_id: str) -> str:
    return arxiv_id.replace("/", "_")


def process_paper(paper: dict, tex_files: dict[str, str], out_dir: Path, max_qubits: int,
                  min_gates: int, keep_partial: bool, seen: set[str]) -> list[dict]:
    rows = []
    macros = paper_macros(tex_files)
    simple = {}
    for text in tex_files.values():
        simple.update(collect_simple_macros(text))
    k = 0
    for fname, text in tex_files.items():
        for found in find_circuits(text):
            k += 1
            cid = f"{safe_id(paper['arxiv_id'])}_c{k}"
            if simple:  # expand \newcommand{\Had}{H}-style macros before reading gate labels
                found.body = expand_simple_macros(found.body, simple)
            try:
                parsed = grid_to_circuit(found)
            except Exception as exc:  # noqa: BLE001
                rows.append({"candidate_id": cid, "status": "parse_error", "problems": str(exc)})
                continue
            body = "\n".join(l for l in parsed.qasm.splitlines() if not l.startswith("//"))
            digest = hashlib.sha256(body.encode()).hexdigest()[:16]
            reason = None
            if digest in seen:
                reason = "duplicate"
            elif not 1 <= parsed.num_qubits <= max_qubits:
                reason = f"{parsed.num_qubits} qubits"
            elif parsed.num_gates < min_gates:
                reason = f"only {parsed.num_gates} gates"
            elif not parsed.fully_parsed and not keep_partial:
                reason = "not fully parsed"
            row = {"candidate_id": cid, "arxiv_id": paper["arxiv_id"], "kind": found.kind,
                   "num_qubits": parsed.num_qubits, "num_gates": parsed.num_gates,
                   "fully_parsed": parsed.fully_parsed, "problems": "; ".join(parsed.problems),
                   "caption": (found.caption or "")[:200]}
            if reason:
                rows.append({**row, "status": f"skipped: {reason}"})
                continue
            seen.add(digest)
            cdir = out_dir / ("" if parsed.fully_parsed else "_partial") / cid
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "snippet.tex").write_text(found.latex)
            (cdir / "draft.qasm").write_text(parsed.qasm)
            ok, msg = render(found.latex, found.kind, macros, cdir / "figure.png")
            render_draft(parsed.qasm, cdir / "draft_render.png")
            meta = {
                "candidate_id": cid, "status": "unreviewed", **paper,
                "tex_file": fname, "latex_kind": found.kind, "caption": found.caption,
                "label": found.label, "num_qubits": parsed.num_qubits, "num_gates": parsed.num_gates,
                "num_measurements": parsed.num_measurements, "fully_parsed": parsed.fully_parsed,
                "problems": parsed.problems, "render_ok": ok, "render_message": msg,
            }
            (cdir / "candidate.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
            rows.append({**row, "status": "saved" if ok else "saved (render failed)"})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--query", help="arXiv API search query, e.g. 'cat:quant-ph AND abs:circuit'")
    group.add_argument("--ids", nargs="+", help="specific arXiv ids")
    ap.add_argument("--max-papers", type=int, default=20)
    ap.add_argument("--start", type=int, default=0, help="offset into search results (for paging)")
    ap.add_argument("--max-qubits", type=int, default=10)
    ap.add_argument("--min-gates", type=int, default=2)
    ap.add_argument("--keep-partial", action="store_true",
                    help="also save circuits with unsupported parts (into candidates/_partial)")
    ap.add_argument("--out", default=str(ROOT / "data" / "real" / "candidates"))
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    papers = search(args.query, args.ids, args.max_papers, args.start)
    print(f"{len(papers)} papers to check")
    seen: set[str] = set()
    all_rows: list[dict] = []
    for i, paper in enumerate(papers, 1):
        time.sleep(DELAY_S)
        print(f"[{i}/{len(papers)}] {paper['arxiv_id']}  {paper['title'][:70]}")
        try:
            tex_files = read_tex_files(_get(EPRINT.format(id=paper["arxiv_id"])))
        except Exception as exc:  # noqa: BLE001
            print(f"   source unavailable: {exc}")
            continue
        if not tex_files:
            print("   no LaTeX source (PDF-only)")
            continue
        rows = process_paper(paper, tex_files, out_dir, args.max_qubits, args.min_gates,
                             args.keep_partial, seen)
        saved = sum(r["status"].startswith("saved") for r in rows)
        print(f"   {len(rows)} circuit(s) found, {saved} saved")
        all_rows += rows

    summary = out_dir / "harvest_log.csv"
    fields = ["candidate_id", "arxiv_id", "kind", "num_qubits", "num_gates", "fully_parsed",
              "status", "problems", "caption"]
    new_file = not summary.exists()
    with open(summary, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerows(all_rows)
    saved = sum(r["status"].startswith("saved") for r in all_rows)
    print(f"\nDone: {len(all_rows)} circuits found, {saved} saved to {out_dir}. Log: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

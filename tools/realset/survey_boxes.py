"""
Survey which labelled boxes quantum-circuit papers draw, to decide which
"standard blocks" the parser prompt and the training data should know.

It reads the LaTeX sources of recent arXiv papers (the same way harvest.py
does: in memory, nothing extracted), finds every quantikz / Qcircuit
circuit, and counts the box labels in it (``\\gate{QFT}``,
``\\gate[wires=3]{U_f}``, ``\\multigate{2}{MAJ}``) and the labels of dashed
groups (``\\gategroup[...]{label=Oracle}``). Plain single-qubit gates (H,
X, R_y(...), ...) are not counted.

Benchmark papers are surveyed separately and only to flag overlap: a block
that a benchmark paper defines (e.g. MAJ in Cuccaro et al.) must not be put
into the prompt or the training data, or the benchmark would leak.

Usage (from the repo root; about 3 s per paper, as arXiv asks):
    python tools/realset/survey_boxes.py \\
        --query 'cat:quant-ph AND abs:circuit' --max-papers 200

Outputs:
    <out>/occurrences.csv   one row per box: paper, label, family, width, ...
    <out>/summary.md        families by number of papers, with an example
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harvest import DELAY_S, EPRINT, _get, read_tex_files, search  # noqa: E402
from latex_circuits import (  # noqa: E402
    clean_label,
    collect_simple_macros,
    expand_simple_macros,
    find_circuits,
    gate_to_qasm,
    read_group,
)

ROOT = Path(__file__).resolve().parents[2]
BOX_COMMAND = re.compile(r"\\(gate|multigate|sgate|gategroup)\b")
WIRES_OPTION = re.compile(r"wires\s*=\s*(\d+)")
# Labels that are ordinary gates or wire furniture, not blocks.
NOT_BLOCKS = {"", "I", "\\cdots", "\\dots", "\\vdots", "...", "M", "meter"}


@dataclass(frozen=True)
class BoxUse:
    """
    One labelled box in one circuit.

    Attributes:
        arxiv_id: The paper.
        label: The label as cleaned LaTeX, e.g. ``QFT^\\dagger``.
        family: The label without its argument, e.g. ``G`` for ``G(1/3)``.
        width: Wires the box spans (1 if not stated).
        kind: ``box`` (a solid gate) or ``group`` (a dashed, labelled group).
        caption: The figure caption, shortened.
    """

    arxiv_id: str
    label: str
    family: str
    width: int
    kind: str
    caption: str


def label_family(label: str) -> str:
    """
    Strip a label's argument: ``G(1/3)`` and ``G(p)`` are both ``G``.

    Args:
        label: The cleaned label.

    Returns:
        str: The family name.
    """
    return re.sub(r"\(.*\)$", "", label).strip()


def is_plain_gate(label: str) -> bool:
    """
    Tell whether a label is an ordinary single-qubit gate.

    Args:
        label: The cleaned label.

    Returns:
        bool: True for H, X, S^\\dagger, R_y(...), P(...) and the like.
    """
    family = label_family(label)
    if gate_to_qasm(label)[0] or gate_to_qasm(family)[0]:
        return True
    return bool(re.fullmatch(r"R_?[xyzXYZ]|P|U_?[123]|Phase|R_?\\phi",
                             family))


def boxes_in(latex: str) -> list[tuple[str, int, str]]:
    """
    Find the labelled boxes and groups in one circuit's LaTeX.

    Args:
        latex: A quantikz or Qcircuit snippet.

    Returns:
        list[tuple[str, int, str]]: (raw label, width, kind) per box.
    """
    found = []
    for match in BOX_COMMAND.finditer(latex):
        command, position = match.group(1), match.end()
        options = ""
        try:
            while position < len(latex) and latex[position] == " ":
                position += 1
            if position < len(latex) and latex[position] == "[":
                options, position = read_group(latex, position, "[", "]")
            if command == "gategroup":
                # quantikz: \gategroup[3,steps=2,...]{Oracle}; Qcircuit's
                # \gategroup{1}{2}{3}{4}{.7em}{--} has numbers, no label.
                if latex[position:position + 1] == "{":
                    label, _ = read_group(latex, position)
                    if label.strip() and not re.fullmatch(r"[\d.\s]+",
                                                          label):
                        found.append((label, wires_from(options), "group"))
                continue
            if latex[position:position + 1] != "{":
                continue
            first, position = read_group(latex, position)
            if command == "multigate":
                label, _ = read_group(latex, position)
                found.append((label, int_or(first, 0) + 1, "box"))
            elif command == "sgate":
                found.append((first, 1, "box"))
            else:
                found.append((first, wires_from(options), "box"))
        except ValueError:
            continue
    return found


def wires_from(options: str) -> int:
    """
    Read a box's width from quantikz options (``wires=3`` or ``3``).

    Args:
        options: The text inside the square brackets.

    Returns:
        int: The number of wires (1 if not given).
    """
    match = WIRES_OPTION.search(options)
    if match:
        return int(match.group(1))
    leading = re.match(r"\s*(\d+)\s*(,|$)", options)
    return int(leading.group(1)) if leading else 1


def int_or(text: str, default: int) -> int:
    """
    Parse an integer, falling back to a default.

    Args:
        text: The text.
        default: Value if it is not an integer.

    Returns:
        int: The value.
    """
    try:
        return int(text.strip())
    except ValueError:
        return default


def survey_paper(arxiv_id: str, tex_files: dict[str, str]) -> list[BoxUse]:
    """
    List every labelled block in one paper's circuits.

    Args:
        arxiv_id: The paper.
        tex_files: Its LaTeX files.

    Returns:
        list[BoxUse]: One entry per block (plain gates left out).
    """
    tex = "\n".join(tex_files.values())
    macros = collect_simple_macros(tex)
    uses = []
    for circuit in find_circuits(tex):
        latex = expand_simple_macros(circuit.latex, macros)
        caption = " ".join((circuit.caption or "").split())[:160]
        for raw, width, kind in boxes_in(latex):
            label = clean_label(raw)
            if label in NOT_BLOCKS or (kind == "box" and is_plain_gate(label)):
                continue
            uses.append(BoxUse(arxiv_id, label, label_family(label), width,
                               kind, caption))
    return uses


def summarize(uses: list[BoxUse], benchmark_families: set[str]) -> str:
    """
    Rank block families by how many papers draw them.

    Args:
        uses: Every block found in the surveyed papers.
        benchmark_families: Families that benchmark papers draw.

    Returns:
        str: A markdown table.
    """
    papers = defaultdict(set)
    widths = defaultdict(Counter)
    kinds = defaultdict(Counter)
    example = {}
    for use in uses:
        papers[use.family].add(use.arxiv_id)
        widths[use.family][use.width] += 1
        kinds[use.family][use.kind] += 1
        example.setdefault(use.family, use)
    lines = [
        "| Family | Papers | Uses | Widths | Box / group | In benchmark |"
        " Example (paper: caption) |",
        "|---|---|---|---|---|---|---|",
    ]
    for family in sorted(papers, key=lambda f: (-len(papers[f]), f)):
        first = example[family]
        width_text = ", ".join(f"{w}×{n}" for w, n in sorted(widths[family]
                                                             .items()))
        kind_text = f"{kinds[family]['box']} / {kinds[family]['group']}"
        flag = "**yes**" if family in benchmark_families else ""
        caption = first.caption.replace("|", "/")[:90]
        lines.append(
            f"| `{family}` | {len(papers[family])} |"
            f" {sum(kinds[family].values())} | {width_text} | {kind_text} |"
            f" {flag} | {first.arxiv_id}: {caption} |"
        )
    return "\n".join(lines) + "\n"


def benchmark_ids(metadata_folder: Path) -> list[str]:
    """
    Read the arXiv ids of the benchmark papers from item metadata.

    Args:
        metadata_folder: data/real/metadata.

    Returns:
        list[str]: Distinct arXiv ids.
    """
    ids = set()
    for path in metadata_folder.glob("*.json"):
        source = json.loads(path.read_text(encoding="utf-8")).get("source", {})
        if source.get("arxiv_id"):
            ids.add(str(source["arxiv_id"]))
    return sorted(ids)


def fetch_and_survey(papers: list[dict]) -> list[BoxUse]:
    """
    Download each paper's source politely and survey it.

    Args:
        papers: Results of harvest.search.

    Returns:
        list[BoxUse]: All blocks found.
    """
    uses = []
    for number, paper in enumerate(papers, start=1):
        if number > 1:
            time.sleep(DELAY_S)
        try:
            tex_files = read_tex_files(_get(EPRINT.format(
                id=paper["arxiv_id"])))
        except Exception as error:  # network or archive problems: skip
            print(f"[{number}/{len(papers)}] {paper['arxiv_id']}: skipped"
                  f" ({error})", flush=True)
            continue
        found = survey_paper(paper["arxiv_id"], tex_files)
        print(f"[{number}/{len(papers)}] {paper['arxiv_id']}: {len(found)}"
              f" blocks", flush=True)
        uses += found
    return uses


def main() -> None:
    """
    Survey the papers and write the occurrence list and summary.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--query", default="cat:quant-ph AND abs:circuit")
    parser.add_argument("--max-papers", type=int, default=200)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--metadata", type=Path,
                        default=ROOT / "data" / "real" / "metadata",
                        help="benchmark metadata (to exclude and flag)")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "results" / "box_survey")
    arguments = parser.parse_args()

    excluded = benchmark_ids(arguments.metadata)
    print(f"Benchmark papers (flagged, not surveyed): {len(excluded)}")
    benchmark_uses = fetch_and_survey(search(ids=excluded,
                                             max_results=len(excluded)))
    benchmark_families = {use.family for use in benchmark_uses}

    papers = [paper for paper in search(arguments.query, None,
                                        arguments.max_papers, arguments.start)
              if paper["arxiv_id"] not in excluded]
    uses = fetch_and_survey(papers)

    arguments.out.mkdir(parents=True, exist_ok=True)
    occurrences = arguments.out / "occurrences.csv"
    with occurrences.open("w", newline="", encoding="utf-8") as handle:
        fields = list(BoxUse.__annotations__)
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(asdict(use) for use in uses)
    summary = (
        f"# Labelled blocks in {len(papers)} papers\n\n"
        f"Query: `{arguments.query}`. Benchmark papers excluded; their "
        f"block families: {', '.join(sorted(benchmark_families)) or 'none'}."
        f"\n\n" + summarize(uses, benchmark_families)
    )
    (arguments.out / "summary.md").write_text(summary, encoding="utf-8")
    print(f"Wrote {arguments.out / 'summary.md'}")


if __name__ == "__main__":
    main()

"""Find quantum circuits drawn in LaTeX (quantikz or Qcircuit) and convert them to draft OpenQASM 3.

Because papers draw circuits with these packages, the LaTeX source states exactly which gate sits on
which wire. That makes it a strong starting point for a reference circuit, but it is a DRAFT: always
compare the rendered figure with the draft before accepting it.

Conventions match QScribe: q[0] is the top wire; classical bits are numbered in the order the
measurements appear (column by column, top to bottom).

Anything the converter cannot express in standard gates (black-box boxes like U_f, multi-qubit
boxes, symbolic angles, open controls, classical wires) is reported in `problems`, and the circuit
is marked as not fully parsed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- brace-aware helpers


def read_group(s: str, i: int, open_ch: str = "{", close_ch: str = "}") -> tuple[str, int]:
    """s[i] must be open_ch. Returns (content, index just past the matching close_ch)."""
    assert s[i] == open_ch
    depth, j = 0, i
    while j < len(s):
        ch = s[j]
        if ch == "\\":  # skip escaped characters like \{ or \}
            j += 2
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return s[i + 1 : j], j + 1
        j += 1
    raise ValueError(f"unbalanced {open_ch}{close_ch}")


def split_top(s: str, sep: str) -> list[str]:
    """Split on `sep` only at brace depth 0."""
    parts, depth, start, j = [], 0, 0, 0
    while j < len(s):
        if s.startswith(sep, j) and depth == 0:
            parts.append(s[start:j])
            j += len(sep)
            start = j
            continue
        ch = s[j]
        if ch == "\\" and not s.startswith(sep, j):
            j += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        j += 1
    parts.append(s[start:])
    return parts


def strip_comments(tex: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", tex)


_SIMPLE_MACRO = re.compile(
    r"\\(?:newcommand|renewcommand|providecommand)\*?\s*\{?\\([A-Za-z]+)\}?\s*\{([^{}\n]*)\}"
    r"|\\def\\([A-Za-z]+)\s*\{([^{}\n]*)\}")


def collect_simple_macros(tex: str) -> dict[str, str]:
    """Zero-argument macros with a simple body, e.g. \\newcommand{\\Had}{H}. Papers often use these
    inside gate labels, so they must be expanded before labels can be recognized."""
    macros = {}
    for m in _SIMPLE_MACRO.finditer(strip_comments(tex)):
        name, body = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        if "#" not in body:
            macros[name] = body
    return macros


def expand_simple_macros(text: str, macros: dict[str, str], rounds: int = 3) -> str:
    for _ in range(rounds):
        changed = False
        for name, body in macros.items():
            new = re.sub(r"\\" + name + r"(?![A-Za-z])", lambda _m: body, text)
            changed |= new != text
            text = new
        if not changed:
            break
    return text


# --------------------------------------------------------------------------- locating circuits


@dataclass
class FoundCircuit:
    kind: str  # "quantikz" | "qcircuit"
    body: str  # the grid (rows separated by \\, cells by &)
    latex: str  # full original snippet, for re-rendering
    start: int
    caption: str | None = None
    label: str | None = None


def _figure_context(tex: str, pos: int) -> tuple[str | None, str | None]:
    begin = max(tex.rfind(r"\begin{figure", 0, pos), tex.rfind(r"\begin{figure*", 0, pos))
    if begin == -1:
        return None, None
    end = tex.find(r"\end{figure", pos)
    if end == -1 or tex.rfind(r"\end{figure", 0, pos) > begin:
        return None, None
    block = tex[begin:end]
    caption = label = None
    c = block.find(r"\caption")
    if c != -1:
        k = c + len(r"\caption")
        if k < len(block) and block[k] == "[":
            _, k = read_group(block, k, "[", "]")
        if k < len(block) and block[k] == "{":
            caption, _ = read_group(block, k)
            caption = " ".join(caption.split())
    m = re.search(r"\\label\{([^}]*)\}", block)
    if m:
        label = m.group(1)
    return caption, label


def find_circuits(tex: str) -> list[FoundCircuit]:
    tex = strip_comments(tex)
    found: list[FoundCircuit] = []
    for m in re.finditer(r"\\begin\{quantikz\}", tex):
        end = tex.find(r"\end{quantikz}", m.end())
        if end == -1:
            continue
        body = tex[m.end() : end]
        stripped = body.lstrip()
        if stripped.startswith("["):  # options like [row sep=0.3cm]
            _, k = read_group(stripped, 0, "[", "]")
            body = stripped[k:]
        caption, label = _figure_context(tex, m.start())
        found.append(FoundCircuit("quantikz", body, tex[m.start() : end + len(r"\end{quantikz}")],
                                  m.start(), caption, label))
    for m in re.finditer(r"\\Qcircuit", tex):
        k = m.end()
        while k < len(tex) and tex[k] != "{":  # skip spacing options like @C=1em @R=.7em
            k += 1
        if k >= len(tex):
            continue
        try:
            body, end = read_group(tex, k)
        except ValueError:
            continue
        caption, label = _figure_context(tex, m.start())
        found.append(FoundCircuit("qcircuit", body, tex[m.start() : end], m.start(), caption, label))
    return sorted(found, key=lambda f: f.start)


# --------------------------------------------------------------------------- cell parsing

_CMD = re.compile(r"\\([A-Za-z]+)\*?")
IGNORED = {
    "qw", "wire", "lstick", "rstick", "ghost", "slice", "gategroup", "push", "midstick", "setwiretype",
    "nghost", "hphantom", "vphantom", "phantom", "barrier", "rule", "hspace", "vspace", "permute",
    "inputgroupv", "inputgroup", "qwbundle", "ket", "bra", "rangle", "langle", "mathrm", "text",
    "textrm", "mathbf", "quad", "qquad", "push", "dstick", "ustick", "gateoutput", "gateinput",
}
CLASSICAL = {"cw", "cwbend", "cwx", "vcw", "cds", "setwiretype"}


@dataclass
class Element:
    row: int
    kind: str  # gate | ctrl | octrl | targ | swap | phase | meter | dot
    arg: str | None = None
    link: int | None = None  # offset to another row (vertical wire)


def _args(cell: str, k: int) -> tuple[str | None, str | None, int]:
    """Read an optional [opt] and an optional {arg} starting at k (whitespace allowed)."""
    opt = arg = None
    j = k
    while j < len(cell) and cell[j] == " ":
        j += 1
    if j < len(cell) and cell[j] == "[":
        opt, j = read_group(cell, j, "[", "]")
    while j < len(cell) and cell[j] == " ":
        j += 1
    if j < len(cell) and cell[j] == "{":
        arg, j = read_group(cell, j)
    return opt, arg, j


def _int(x: str | None, default: int | None = None) -> int | None:
    try:
        return int(str(x).strip())
    except (TypeError, ValueError):
        return default


def parse_cell(cell: str, row: int, kind: str, problems: list[str]) -> list[Element]:
    out: list[Element] = []
    k = 0
    while True:
        m = _CMD.search(cell, k)
        if not m:
            break
        name = m.group(1)
        opt, arg, k = _args(cell, m.end())
        if name in ("gate",):
            if opt and (re.fullmatch(r"\s*\d+\s*", opt) and int(opt) > 1 or "wires=" in opt and
                        not re.search(r"wires\s*=\s*1\b", opt)):
                problems.append(f"multi-qubit box '{arg}' on row {row}")
            else:
                out.append(Element(row, "gate", arg))
        elif name in ("multigate", "sgate"):
            problems.append(f"multi-qubit box '{arg}' on row {row}")
        elif name == "ctrl":
            out.append(Element(row, "ctrl", link=_int(arg, 0)))
        elif name in ("octrl", "ctrlo"):
            problems.append(f"open control on row {row}")
            out.append(Element(row, "octrl", link=_int(arg, 0)))
        elif name in ("control", "controlo"):
            out.append(Element(row, "dot"))
        elif name == "phase":
            out.append(Element(row, "phase", arg if arg and arg.strip() else None))
        elif name in ("targ",):
            out.append(Element(row, "targ"))
        elif name == "swap":
            out.append(Element(row, "swap", link=_int(arg, 0)))
        elif name in ("targX", "qswap"):
            out.append(Element(row, "swap"))
        elif name == "meter" or name == "meterB" or name == "measuretab":
            out.append(Element(row, "meter"))
        elif name == "measure":
            out.append(Element(row, "meter"))
        elif name in ("qwx", "vqw"):
            # Qcircuit: \qwx[k] (default -1); quantikz: \vqw{k}
            offset = _int(opt if name == "qwx" else arg, -1 if name == "qwx" else None)
            if offset is not None:
                out.append(Element(row, "wirelink", link=offset))
        elif name in CLASSICAL:
            problems.append(f"classical wire/control (\\{name}) on row {row}")
        elif name in IGNORED:
            pass
        else:
            problems.append(f"unrecognized command \\{name} on row {row}")
    return out


# --------------------------------------------------------------------------- gate labels → QASM

SIMPLE = {"H": "h", "X": "x", "Y": "y", "Z": "z", "S": "s", "T": "t", "I": "id", "NOT": "x",
          "S^\\dagger": "sdg", "S^\\dag": "sdg", "S^{-1}": "sdg", "S^-1": "sdg",
          "T^\\dagger": "tdg", "T^\\dag": "tdg", "T^{-1}": "tdg", "T^-1": "tdg",
          "\\sqrt{X}": "sx", "\\sqrtX": "sx"}
PHASE_OF = {"z": "pi", "s": "pi/2", "t": "pi/4", "sdg": "-pi/2", "tdg": "-pi/4"}


def clean_label(label: str) -> str:
    s = label or ""
    s = s.replace("$", "")
    s = re.sub(r"\\(mathrm|text|textrm|mathsf|mathit|operatorname|mathbf)\s*\{([^{}]*)\}", r"\2", s)
    s = s.replace("\\,", "").replace("\\!", "").replace("\\ ", "").replace(" ", "")
    s = s.replace("^{\\dagger}", "^\\dagger").replace("^{\\dag}", "^\\dag")
    s = re.sub(r"\{([A-Za-z])\}", r"\1", s)  # R_{z} -> R_z
    return s


def parse_angle(text: str) -> str | None:
    """Convert a LaTeX angle like -\\pi/2 or \\frac{\\pi}{4} into a numeric QASM expression."""
    s = clean_label(text)
    s = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = s.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*")
    s = re.sub(r"(\d)pi", r"\1*pi", s)
    s = re.sub(r"\(([\w.]+)\)/\(([\w.]+)\)", r"\1/\2", s)  # (pi)/(4) -> pi/4
    if not s or not re.fullmatch(r"[0-9.+\-*/() ]*", s.replace("pi", "")):
        return None
    if not re.search(r"\d|pi", s):
        return None
    return s


def gate_to_qasm(label: str) -> tuple[str | None, str | None]:
    """Return (qasm gate name, angle or None), or (None, None) if not a standard gate."""
    s = clean_label(label)
    if s in SIMPLE:
        return SIMPLE[s], None
    m = re.fullmatch(r"R_?([xyzXYZ])\((.+)\)", s)
    if m:
        angle = parse_angle(m.group(2))
        return ("r" + m.group(1).lower(), angle) if angle else (None, None)
    m = re.fullmatch(r"(?:P|R_?\\phi|U_?1|Phase)\((.+)\)", s)
    if m:
        angle = parse_angle(m.group(1))
        return ("p", angle) if angle else (None, None)
    return None, None


# --------------------------------------------------------------------------- grid → circuit


@dataclass
class ParsedCircuit:
    num_qubits: int
    qasm: str
    fully_parsed: bool
    problems: list[str] = field(default_factory=list)
    num_gates: int = 0
    num_measurements: int = 0


def _component_ops(elems: list[Element], problems: list[str], col: int) -> list[str]:
    by = {}
    for e in elems:
        by.setdefault(e.kind, []).append(e)
    controls = by.get("ctrl", []) + by.get("dot", []) + by.get("octrl", [])
    targs, gates, swaps = by.get("targ", []), by.get("gate", []), by.get("swap", [])
    phases, meters = by.get("phase", []), by.get("meter", [])
    rows = sorted({e.row for e in elems if e.kind != "wirelink"})
    if not rows:
        return []
    where = f"column {col}, rows {rows}"
    ops: list[str] = []

    if len(rows) == 1 and not (targs and controls):
        e = next(e for e in elems if e.kind != "wirelink")
        if e.kind == "gate":
            name, angle = gate_to_qasm(e.arg or "")
            if name is None:
                problems.append(f"non-standard or symbolic gate '{e.arg}' ({where})")
            elif name != "id":
                ops.append(f"{name}({angle}) q[{e.row}];" if angle else f"{name} q[{e.row}];")
        elif e.kind == "targ":
            ops.append(f"x q[{e.row}];")
        elif e.kind == "phase":
            angle = parse_angle(e.arg or "")
            ops.append(f"p({angle}) q[{e.row}];") if angle else problems.append(f"phase '{e.arg}' ({where})")
        elif e.kind == "meter":
            ops.append(f"MEASURE q[{e.row}];")
        elif e.kind in ("ctrl", "dot", "octrl"):
            problems.append(f"control with nothing to control ({where})")
        return ops

    if meters:
        problems.append(f"measurement linked to other gates (classical control?) ({where})")
        return ops
    if targs and not gates and not swaps and not phases:
        if len(targs) != 1:
            problems.append(f"{len(targs)} targets in one controlled-X ({where})")
        elif len(controls) == 1:
            ops.append(f"cx q[{controls[0].row}], q[{targs[0].row}];")
        elif len(controls) == 2:
            ops.append(f"ccx q[{controls[0].row}], q[{controls[1].row}], q[{targs[0].row}];")
        else:
            problems.append(f"{len(controls)}-controlled X not supported ({where})")
        return ops
    if gates and len(gates) == 1 and not targs and not swaps and not phases:
        name, angle = gate_to_qasm(gates[0].arg or "")
        t = gates[0].row
        if name is None:
            problems.append(f"controlled non-standard gate '{gates[0].arg}' ({where})")
        elif len(controls) != 1:
            if name == "x" and len(controls) == 2:
                ops.append(f"ccx q[{controls[0].row}], q[{controls[1].row}], q[{t}];")
            else:
                problems.append(f"{len(controls)}-controlled {name} not supported ({where})")
        else:
            c = controls[0].row
            if name in ("x", "y", "z", "h"):
                ops.append(f"c{name} q[{c}], q[{t}];")
            elif name in PHASE_OF:
                ops.append(f"cp({PHASE_OF[name]}) q[{c}], q[{t}];")
            elif name in ("rx", "ry", "rz", "p"):
                ops.append(f"c{name}({angle}) q[{c}], q[{t}];")
            else:
                problems.append(f"controlled {name} not supported ({where})")
        return ops
    if swaps and not targs and not gates and not phases:
        if len(swaps) != 2:
            problems.append(f"{len(swaps)} swap ends ({where})")
        elif not controls:
            ops.append(f"swap q[{swaps[0].row}], q[{swaps[1].row}];")
        elif len(controls) == 1:
            ops.append(f"cswap q[{controls[0].row}], q[{swaps[0].row}], q[{swaps[1].row}];")
        else:
            problems.append(f"multi-controlled swap not supported ({where})")
        return ops
    dots = controls + phases
    if len(dots) == 2 and not targs and not gates and not swaps:
        labelled = [p for p in phases if p.arg]
        a, b = dots[0].row, dots[1].row
        if not labelled:
            ops.append(f"cz q[{a}], q[{b}];")
        else:
            angle = parse_angle(labelled[0].arg)
            ops.append(f"cp({angle}) q[{a}], q[{b}];") if angle else problems.append(
                f"controlled phase '{labelled[0].arg}' ({where})")
        return ops
    problems.append(f"unrecognized column structure ({where})")
    return ops


def grid_to_circuit(found: FoundCircuit) -> ParsedCircuit:
    problems: list[str] = []
    raw_rows = split_top(found.body, r"\\")
    rows = []
    for r in raw_rows:
        r = re.sub(r"^\s*\[[^\]]*\]", "", r)  # row spacing like \\[2pt]
        if r.strip():
            rows.append(split_top(r, "&"))
    n = len(rows)
    if n == 0:
        return ParsedCircuit(0, "", False, ["empty circuit"])
    ncols = max(len(r) for r in rows)
    lines: list[str] = []
    for col in range(ncols):
        elems: list[Element] = []
        for r, cells in enumerate(rows):
            if col < len(cells):
                elems += parse_cell(cells[col], r, found.kind, problems)
        if not elems:
            continue
        parent = {e.row: e.row for e in elems}

        def find(x):
            while parent.setdefault(x, x) != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for e in elems:
            if e.link:
                other = e.row + e.link
                if not 0 <= other < n:
                    problems.append(f"vertical link off the grid (column {col}, row {e.row})")
                    continue
                parent.setdefault(other, other)
                parent[find(e.row)] = find(other)
        groups: dict[int, list[Element]] = {}
        for e in elems:
            groups.setdefault(find(e.row), []).append(e)
        for g in sorted(groups.values(), key=lambda g: min(e.row for e in g)):
            lines += _component_ops(g, problems, col)

    n_meas = sum(1 for l in lines if l.startswith("MEASURE"))
    out, ci = [], 0
    for l in lines:
        if l.startswith("MEASURE"):
            q = l[len("MEASURE "):-1]
            out.append(f"c[{ci}] = measure {q};")
            ci += 1
        else:
            out.append(l)
    header = ["OPENQASM 3.0;", 'include "stdgates.inc";',
              "// DRAFT converted from LaTeX; verify against the rendered figure.",
              "// q[0] = top wire.", f"qubit[{n}] q;"]
    if n_meas:
        header.append(f"bit[{n_meas}] c;")
    qasm = "\n".join(header + out) + "\n"
    n_gates = len(out) - n_meas
    if n_gates == 0:
        problems.append("no gates found")
    return ParsedCircuit(n, qasm, not problems, sorted(set(problems)), n_gates, n_meas)

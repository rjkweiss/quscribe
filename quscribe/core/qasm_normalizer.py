"""
Deterministic fixes for common slips in model-written OpenQASM 3.

Small models often write a correct circuit in slightly wrong syntax:
uppercase gate names (``CX``), function-call style (``cx(q[0], q[1])``),
OpenQASM 2 declarations (``qreg q[3];``) or the wrong include file. Each fix
here rewrites one such slip into the form the loader accepts. Every fix
applied is reported by name, so evaluation can count how often the
normalizer changed a program instead of hiding it.

The normalizer only runs after the original program has failed to load, so
a valid program is never changed.
"""

import re
from dataclasses import dataclass

STANDARD_GATES = frozenset({
    "id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "p", "phase",
    "rx", "ry", "rz", "u1", "u2", "u3", "cx", "cy", "cz", "ch", "cp",
    "cphase", "crx", "cry", "crz", "cu", "swap", "ccx", "cswap",
})
# Names models use for standard gates that stdgates.inc spells differently.
GATE_ALIASES = {
    "cnot": "cx",
    "ccnot": "ccx",
    "toffoli": "ccx",
    "fredkin": "cswap",
    "sdag": "sdg",
    "tdag": "tdg",
    "sdagger": "sdg",
    "tdagger": "tdg",
    "i": "id",
}

QUBIT_REFERENCE = r"[A-Za-z_]\w*(?:\[\d+\])?"
INCLUDE_PATTERN = re.compile(r'include\s+"(?!stdgates\.inc")[^"]*"\s*;')
VERSION_PATTERN = re.compile(r"OPENQASM\s+2(?:\.\d+)?\s*;")
QREG_PATTERN = re.compile(r"^(\s*)qreg\s+(\w+)\s*\[(\d+)\]\s*;", re.MULTILINE)
CREG_PATTERN = re.compile(r"^(\s*)creg\s+(\w+)\s*\[(\d+)\]\s*;", re.MULTILINE)
ARROW_MEASURE_PATTERN = re.compile(
    rf"^(\s*)measure\s+({QUBIT_REFERENCE})\s*->\s*({QUBIT_REFERENCE})\s*;",
    re.MULTILINE,
)
# A statement starts a line or follows the previous statement's semicolon.
STATEMENT_START = r"(^|;)([ \t]*)"
# cx(q[0], q[1]);  ->  cx q[0], q[1];   (only when every argument is a qubit)
CALL_STYLE_PATTERN = re.compile(
    rf"{STATEMENT_START}([A-Za-z_]\w*)\s*\(\s*({QUBIT_REFERENCE}"
    rf"(?:\s*,\s*{QUBIT_REFERENCE})*)\s*\)\s*;",
    re.MULTILINE,
)
# The gate name at the start of a statement, before its qubits or angles.
GATE_NAME_PATTERN = re.compile(
    rf"{STATEMENT_START}([A-Za-z_]\w*)(?=[ \t]*[ \t(])", re.MULTILINE
)
KEYWORDS = frozenset({
    "openqasm", "include", "qubit", "bit", "gate", "measure", "reset",
    "barrier", "if", "for", "while", "let", "const", "def", "return", "ctrl",
    "negctrl", "inv", "pow", "input", "output", "box", "u", "gphase",
})


@dataclass(frozen=True)
class NormalizedQasm:
    """
    A program after the syntax fixes, and the fixes that changed it.

    Attributes:
        text: The rewritten program.
        fixes: Names of the fixes that changed something, in order.
    """

    text: str
    fixes: tuple[str, ...]


def _canonical_gate_name(name: str) -> str | None:
    """
    Map a gate name to its stdgates.inc spelling, if it is a standard gate.

    Args:
        name: The name as the model wrote it.

    Returns:
        str | None: The standard name, or None when the name is not a
            standard gate (a custom gate or a keyword).
    """
    lowered = name.lower()
    if lowered in KEYWORDS:
        return None
    lowered = GATE_ALIASES.get(lowered, lowered)
    return lowered if lowered in STANDARD_GATES else None


def _fix_gate_names(text: str) -> str:
    """
    Rewrite standard gate names to lowercase stdgates.inc names.

    Args:
        text: The program.

    Returns:
        str: The program with ``CX``/``CNOT``/``H`` written as ``cx``/``h``.
    """
    def replace(match: re.Match) -> str:
        start, indent, name = match.groups()
        canonical = _canonical_gate_name(name)
        if canonical is None or canonical == name:
            return match.group(0)
        return f"{start}{indent}{canonical}"

    return GATE_NAME_PATTERN.sub(replace, text)


def normalize_qasm(qasm_text: str) -> NormalizedQasm:
    """
    Apply every syntax fix and report which ones changed the program.

    Args:
        qasm_text: The program as the model wrote it.

    Returns:
        NormalizedQasm: The rewritten program and the fixes applied.
    """
    steps = (
        ("openqasm_version",
         lambda text: VERSION_PATTERN.sub("OPENQASM 3.0;", text)),
        ("include_file",
         lambda text: INCLUDE_PATTERN.sub('include "stdgates.inc";', text)),
        ("qreg_creg",
         lambda text: CREG_PATTERN.sub(
             r"\1bit[\3] \2;", QREG_PATTERN.sub(r"\1qubit[\3] \2;", text))),
        ("arrow_measure",
         lambda text: ARROW_MEASURE_PATTERN.sub(r"\1\3 = measure \2;", text)),
        ("call_style_gates",
         lambda text: CALL_STYLE_PATTERN.sub(r"\1\2\3 \4;", text)),
        ("gate_names", _fix_gate_names),
    )

    fixes = []
    text = qasm_text
    for name, fix in steps:
        fixed = fix(text)
        if fixed != text:
            fixes.append(name)
            text = fixed
    return NormalizedQasm(text=text, fixes=tuple(fixes))


def parse_failure_hint(qasm_text: str) -> str:
    """
    Suggest a fix for a program that still fails after normalizing.

    Args:
        qasm_text: The program that failed to load.

    Returns:
        str: One sentence to add to the feedback, or "" if no hint applies.
    """
    if re.search(r"^\s*gate\s+\w+\s+qubit\s*\[", qasm_text, re.MULTILINE):
        return (
            " A gate definition names its qubit arguments, e.g. "
            "`gate maj a, b, c { cx c, b; cx c, a; ccx a, b, c; }`, and is "
            "applied as `maj q[0], q[1], q[2];`."
        )
    if re.search(r"^\s*q\[\d+\]\s*=", qasm_text, re.MULTILINE):
        return " Apply a gate as `h q[0];`, not as an assignment."
    return ""

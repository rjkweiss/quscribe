"""
Conventions shared by prompts & code, so both agree on qubit and bit ordering.

Keeping the prompt wording and the matching conversion function in one module
ensures the model and the verifier never drift apart.
"""

QUBIT_ORDER_CONVENTION = (
    "Number qubits from the top wire of the figure downwards: the top wire is "
    "q[0], the wire below it is q[1], and so on."
)

BITSTRING_CONVENTION = (
    "Write every bitstring with the bit of the first listed qubit as the "
    "leftmost character; when no qubits are listed, the leftmost "
    "character is q[0]."
)

# A model replies with this marker instead of a program when the figure
# is underspecified.
UNDERSPECIFIED_MARKER = "UNDERSPECIFIED:"

QASM_FORMAT_RULES = f"""Write the circuit as an OpenQASM 3 program that
follows these rules:
- Start with `OPENQASM 3.0;` followed by `include "stdgates.inc";`.
- Declare a single qubit register named q, e.g. `qubit[3] q;`.
    {QUBIT_ORDER_CONVENTION}
- Use gates from stdgates.inc: h, x, y, z, s, sdg, t, tdg, sx, rx, ry, rz, p,
    cx, cy, cz, ch, cp, crx, cry, crz, swap, ccx, cswap.
- Write gate names in lowercase and apply each gate as `cx q[0], q[1];`,
    not `CX q[0], q[1];` or `cx(q[0], q[1]);`.
- Write controlled phase gates with cp: a controlled-S is `cp(pi/2)` and a
    controlled-T is `cp(pi/4)`.
- Use numeric angles, writing multiples of pi with the `pi` constant, e.g.
    `rz(pi/4) q[0];`.
- When the figure groups gates in a labelled box (such as U_f, Oracle or QFT†),
    declare that group as a `gate` named after the label, using letters, digits
    and underscores only (e.g. `U_f`, `QFT_dagger`), and apply it where the
    box appears, so the program keeps the figure's structure. A gate names
    its qubit arguments: `gate U_f a, b {{ cx a, b; }}`, applied as
    `U_f q[0], q[1];`.
- A box labelled with a standard name stands for the standard circuit,
    even when no gates are drawn inside: QFT (on each wire from the top, H
    then controlled phases pi/2, pi/4, ... from the wires below, then swaps
    reversing the wire order), QFT† or QFT^-1 (its inverse), Toffoli or
    CCNOT (ccx), Fredkin or CSWAP (cswap), CCZ (h on the target, ccx, h),
    and Grover's diffusion operator (H and X on every wire, a
    multi-controlled Z, then X and H). Declare it as a `gate` with that
    content, unless the caption or text defines it differently (for
    example a QFT without the final swaps).
- Standard notation needs no definition either: H^⊗n or X^⊗n is that gate
    on every wire the box spans; e^{{-iθX}}, e^{{-iθY}} and e^{{-iθZ}} are
    rx(2θ), ry(2θ) and rz(2θ), so e^{{iθZ}} is rz(-2θ); a box labelled X† or
    X^-1, where X is defined in the figure, caption or text, is X's gates
    in reverse order, each inverted; X^k is X applied k times.
- A dashed outline only groups gates: when wires run through it, the gates
    drawn inside are its contents, even if there is only one. A box is opaque
    only when it is a solid block with no gates visible inside. Build an
    opaque box's gate from the caption or text when they define it precisely
    (e.g. "f(x) = x0 ⊕ x2"). If an opaque box is not defined there either,
    never invent its contents: reply with the single line
    `{UNDERSPECIFIED_MARKER} <what is missing>` instead of a program.
- The same holds for a rotation angle written only as a symbol (such as φ or
    θ): use the value the caption or text gives it. If neither gives one,
    never pick a value yourself; reply
    `{UNDERSPECIFIED_MARKER} <what is missing>` instead of a program.
- If the figure is a circuit identity (two circuits joined by "="), transcribe
    only the right-hand side.
- Include measurements only when the figure shows them: declare `bit[n] c;`
    and write `c[i] = measure q[j];`.
- Ignore barriers, slice labels and unlabelled dashed boxes. A dashed box
    labelled "repeat k times" or "×k" means its gates are applied k times
    in a row.
- Put only the program inside the block, without comments.
- Return the program in a single fenced block that starts with ```qasm.
"""


def swap_bitstring_endianness(bitstring: str) -> str:
    """
    Convert between the conventional (q[0] leftmost) and Qiskit (q[0]
    rightmost) orders.

    Reversing the string is its own inverse, so the same function converts in
    both directions.

    Args:
        bitstring: A bitstring in either ordering.

    Returns:
        str: The bitstring in the other ordering.
    """
    return bitstring[::-1]

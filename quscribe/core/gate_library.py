"""
Named gates that papers claim a circuit implements ("this is a Toffoli",
"this is the QFT"), as matrices in the paper convention.

Every matrix here uses the paper convention: the first qubit the gate acts
on is the leftmost (most significant) bit of the row and column index. For
a controlled gate, the controls come first. ``as_qiskit_operator`` converts
to Qiskit's order, where the first qubit is the least significant bit.
"""

from collections.abc import Callable

import numpy
from qiskit.quantum_info import Operator

from quscribe.errors import ResponseValidationError

SQRT_HALF = 1 / numpy.sqrt(2)

HADAMARD = numpy.array([[1, 1], [1, -1]]) * SQRT_HALF
PAULI_X = numpy.array([[0, 1], [1, 0]])
PAULI_Y = numpy.array([[0, -1j], [1j, 0]])
PAULI_Z = numpy.diag([1, -1])
PHASE_S = numpy.diag([1, 1j])
SQRT_X = 0.5 * numpy.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])


def controlled(base: numpy.ndarray, control_count: int = 1) -> numpy.ndarray:
    """
    Build a controlled gate, with the controls as the leftmost qubits.

    Args:
        base: The target gate's matrix.
        control_count: Number of control qubits.

    Returns:
        numpy.ndarray: Identity everywhere except the bottom-right block,
            which is ``base`` (all controls equal to 1).
    """
    size = base.shape[0] * 2**control_count
    matrix = numpy.eye(size, dtype=complex)
    matrix[-base.shape[0]:, -base.shape[0]:] = base
    return matrix


def swap_matrix() -> numpy.ndarray:
    """
    Return the two-qubit SWAP gate.

    Returns:
        numpy.ndarray: The 4x4 SWAP matrix.
    """
    return numpy.array(
        [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex
    )


def qft_matrix(qubit_count: int, with_swaps: bool = True) -> numpy.ndarray:
    """
    Return the quantum Fourier transform on ``qubit_count`` qubits.

    With swaps, QFT|j> = sum_k exp(2 pi i j k / N) |k> / sqrt(N), where j and
    k are read with the top wire as the most significant bit. Without the
    final swaps (as many figures draw it), the output bits come out in
    reverse order.

    Args:
        qubit_count: Number of qubits.
        with_swaps: Whether the circuit ends with the bit-reversal swaps.

    Returns:
        numpy.ndarray: The 2^n x 2^n matrix.
    """
    dimension = 2**qubit_count
    indices = numpy.arange(dimension)
    matrix = numpy.exp(
        2j * numpy.pi * numpy.outer(indices, indices) / dimension
    ) / numpy.sqrt(dimension)
    if with_swaps:
        return matrix
    reversed_order = [
        int(format(index, f"0{qubit_count}b")[::-1], 2) for index in indices
    ]
    return matrix[reversed_order, :]


def w_gate_matrix() -> numpy.ndarray:
    """
    Return the two-qubit W gate (Amy et al. 2013): a Hadamard on the
    span of |01> and |10>.

    Returns:
        numpy.ndarray: The 4x4 W matrix.
    """
    matrix = numpy.eye(4, dtype=complex)
    matrix[1:3, 1:3] = HADAMARD
    return matrix


# Gate name -> function of the qubit count the claim covers.
_FIXED_GATES: dict[str, numpy.ndarray] = {
    "cx": controlled(PAULI_X),
    "cy": controlled(PAULI_Y),
    "cz": controlled(PAULI_Z),
    "ch": controlled(HADAMARD),
    "cs": controlled(PHASE_S),
    "csx": controlled(SQRT_X),
    "swap": swap_matrix(),
    "ccx": controlled(PAULI_X, 2),
    "ccz": controlled(PAULI_Z, 2),
    "cswap": controlled(swap_matrix(), 1),
    "w": w_gate_matrix(),
}
_SIZED_GATES: dict[str, Callable[[int], numpy.ndarray]] = {
    "qft": lambda qubit_count: qft_matrix(qubit_count, with_swaps=True),
    "qft_no_swaps": lambda qubit_count: qft_matrix(
        qubit_count, with_swaps=False
    ),
    "iqft": lambda qubit_count: qft_matrix(qubit_count).conj().T,
    "mcx": lambda qubit_count: controlled(PAULI_X, qubit_count - 1),
    "identity": lambda qubit_count: numpy.eye(2**qubit_count),
}
GATE_ALIASES = {
    "cnot": "cx",
    "controlled_not": "cx",
    "toffoli": "ccx",
    "ccnot": "ccx",
    "fredkin": "cswap",
    "controlled_swap": "cswap",
    "controlled_hadamard": "ch",
    "controlled_s": "cs",
    "controlled_sqrt_x": "csx",
    "controlled_v": "csx",
    "qft3": "qft",
    "quantum_fourier_transform": "qft",
    "qft_output_reversed": "qft_no_swaps",
    "inverse_qft": "iqft",
    "qft_dagger": "iqft",
    "c3x": "mcx",
    "c4x": "mcx",
    "multi_controlled_x": "mcx",
    "w_gate": "w",
}
KNOWN_GATE_NAMES = tuple(sorted({*_FIXED_GATES, *_SIZED_GATES, *GATE_ALIASES}))


def named_gate_matrix(name: str, qubit_count: int) -> numpy.ndarray:
    """
    Look up a named gate's matrix in the paper convention.

    Args:
        name: Gate name or alias, case-insensitive (e.g. "Toffoli", "qft").
        qubit_count: Number of qubits the claim says the gate acts on.

    Returns:
        numpy.ndarray: The gate matrix.

    Raises:
        ResponseValidationError: If the name is unknown or the size is wrong.
    """
    key = name.strip().lower().replace(" ", "_").replace("-", "_")
    key = GATE_ALIASES.get(key, key)
    if key in _SIZED_GATES:
        if qubit_count < (2 if key == "mcx" else 1):
            raise ResponseValidationError(f'"{name}" needs more qubits.')
        return _SIZED_GATES[key](qubit_count)
    if key not in _FIXED_GATES:
        raise ResponseValidationError(
            f'Unknown gate "{name}". Use one of: '
            f'{", ".join(KNOWN_GATE_NAMES)}.'
        )
    matrix = _FIXED_GATES[key]
    if matrix.shape[0] != 2**qubit_count:
        raise ResponseValidationError(
            f'"{name}" acts on {int(numpy.log2(matrix.shape[0]))} qubits, '
            f"but the claim lists {qubit_count}."
        )
    return matrix


def as_qiskit_operator(paper_matrix: numpy.ndarray) -> Operator:
    """
    Convert a paper-convention matrix into a Qiskit operator.

    Args:
        paper_matrix: Matrix whose first qubit is the most significant bit.

    Returns:
        Operator: The same gate with Qiskit's qubit order, so appending it
            to qubits [a, b, ...] puts the matrix's first qubit on a.
    """
    return Operator(paper_matrix).reverse_qargs()

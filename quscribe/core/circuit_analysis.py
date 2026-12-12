"""
Circuit simulation and comparison shared by the generator,
verifier and evaluation.
"""

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import NamedTuple

import numpy
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Statevector, process_fidelity

from quscribe.errors import CircuitAnalysisError

# operations that carry no unitary action;
# static circuits are compared without them.
NON_UNITARY_OPERATION_NAMES = frozenset({"barrier", "measure", "delay"})
PARAMETER_SIGNIFICANT_DIGITS = 6
# Above this size a full unitary is too big to build: a 2^n x 2^n matrix is
# about 16 MB at 10 qubits but about 4 GB at 14. Larger circuits are compared
# by what they do to a few random input states instead.
MAX_EXACT_UNITARY_QUBITS = 10
RANDOM_STATE_SAMPLES = 8
RANDOM_STATE_SEED = 6180  # Fixed, so repeated runs give the same numbers.
DEFAULT_REFERENCE_DESCRIPTION = "the reference circuit"


class GateSignature(NamedTuple):
    """
    Hashable description of one gate application, used for gate-level diffs.

    Attributes:
        name: The gate name, e.g. ``"cx"``.
        qubits: Indices of the qubits the gate acts on, in argument order.
        parameters: Gate parameters formatted as strings.
    """

    name: str
    qubits: tuple[int, ...]
    parameters: tuple[str, ...]

    def describe(self) -> str:
        """
        Format the signature for humans and for repair prompts.

        Returns:
            str: For example ``"rz(0.785398) on q[1]"``.
        """
        parameter_text = (
            f"({', '.join(self.parameters)})" if self.parameters else ""
        )
        qubit_text = ", ".join(
            f"q[{qubit_index}]" for qubit_index in self.qubits
        )

        return f"{self.name}{parameter_text} on {qubit_text}"


@dataclass(frozen=True)
class CircuitComparison:
    """
    Result of comparing a candidate circuit with a reference circuit.

    Attributes:
        fidelity: Process fidelity between the two unitaries (0.0 to 1.0).
        is_equivalent: Whether the fidelity meets the threshold and, when
            measurements are compared, the measurements match.
        differences: Gate-level and measurement differences; empty when
            equivalent.
        measurements_match: Whether both circuits measure the same qubits
            into the same classical bits (True when not compared).
    """

    fidelity: float
    is_equivalent: bool
    differences: tuple[str, ...] = ()
    measurements_match: bool = True


@contextmanager
def _analysis_errors(action_description: str) -> Iterator[None]:
    """
    Translate Qiskit simulation failures into ``CircuitAnalysisError``.

    Args:
        action_description: action being attempted, used in the error message.

    Returns:
        Iterator[None]: A context manager that yields once.

    Raises:
        CircuitAnalysisError: If the wrapped block raises a simulation error.
    """
    try:
        yield
    except (QiskitError, TypeError, ValueError) as error:
        raise CircuitAnalysisError(
            f"Could not {action_description}: {error}") from error


def strip_non_unitary_operations(circuit: QuantumCircuit) -> QuantumCircuit:
    """
    Copy a circuit without measurements, barriers, delays or classical bits.

    Args:
        circuit: The circuit to copy.

    Returns:
        QuantumCircuit: A purely unitary circuit on the same number of qubits.
    """
    unitary_circuit = QuantumCircuit(
        circuit.num_qubits,
        global_phase=circuit.global_phase
    )

    for instruction in circuit.data:
        if instruction.operation.name in NON_UNITARY_OPERATION_NAMES:
            continue

        qubit_indices = [
            circuit.find_bit(qubit).index for qubit in instruction.qubits
        ]
        unitary_circuit.append(instruction.operation, qubit_indices)

    return unitary_circuit


def simulate_statevector(
    circuit: QuantumCircuit,
    initial_state: Statevector | None = None
) -> Statevector:
    """
    Simulate the ideal output state of circuit.

    Args:
        circuit: The circuit to simulate; final measurements are ignored.
        initial_state: The input state; None starts from all zeros.

    Returns:
        Statevector: The output state.

    Raises:
        CircuitAnalysisError: If the circuit cannot be simulated, or the
            input state has the wrong number of qubits.
    """
    with _analysis_errors("simulate the circuit"):
        unitary_circuit = strip_non_unitary_operations(circuit)
        if initial_state is None:
            return Statevector(unitary_circuit)
        if initial_state.num_qubits != circuit.num_qubits:
            raise ValueError(
                f"the input state has {initial_state.num_qubits} qubits but "
                f"the circuit has {circuit.num_qubits}"
            )
        return initial_state.evolve(unitary_circuit)


def subspace_unitary_fidelity(
    candidate: QuantumCircuit,
    target: QuantumCircuit,
    ancilla_zero_qubits: tuple[int, ...] = (),
) -> float:
    """
    Compare a circuit with a target circuit, optionally only on inputs where
    some ancilla qubits start in |0>.

    Equal to the process fidelity |Tr(U^dagger V)|^2 / d^2 when no ancillas
    are given. With ancillas, only the columns (inputs) where every ancilla
    is 0 are compared, which is what "equal when the ancilla starts in |0>"
    means in a paper. Global phase is ignored either way. Circuits with more
    than ``MAX_EXACT_UNITARY_QUBITS`` qubits are compared on random input
    states from that subspace instead.

    Args:
        candidate: The circuit under test (measurements are ignored).
        target: The circuit it should equal, on the same number of qubits.
        ancilla_zero_qubits: Qubits assumed to start in |0>.

    Returns:
        float: Fidelity in [0, 1]; 0.0 when the qubit counts differ.

    Raises:
        CircuitAnalysisError: If either circuit cannot be analyzed.
    """
    if candidate.num_qubits != target.num_qubits:
        return 0.0
    if candidate.num_qubits > MAX_EXACT_UNITARY_QUBITS:
        return random_state_fidelity(candidate, target, ancilla_zero_qubits)
    with _analysis_errors("compute the circuit unitaries"):
        candidate_matrix = Operator(
            strip_non_unitary_operations(candidate)
        ).data
        target_matrix = Operator(strip_non_unitary_operations(target)).data
    columns = numpy.flatnonzero(
        _zero_qubit_mask(candidate.num_qubits, ancilla_zero_qubits)
    )
    overlap = numpy.vdot(
        target_matrix[:, columns], candidate_matrix[:, columns]
    )
    return min(1.0, float(abs(overlap) / len(columns)) ** 2)


def random_state_fidelity(
    candidate: QuantumCircuit,
    reference: QuantumCircuit,
    zero_qubits: tuple[int, ...] = (),
    sample_count: int = RANDOM_STATE_SAMPLES,
    seed: int = RANDOM_STATE_SEED,
) -> float:
    """
    Estimate the process fidelity of two large circuits without building
    their matrices, from what they do to random input states.

    Both circuits are applied to the same random states psi and the overlaps
    |<psi|U^dagger V|psi>|^2 are averaged. That average equals
    (d F + 1) / (d + 1), where F is the process fidelity and d = 2^n, so for
    the large circuits this is used on it is F to within 1/d. Random states
    spread over every basis state, so a single wrong gate anywhere shows up.
    Memory is a few state vectors (2^n numbers each), not a 2^n x 2^n matrix.

    Args:
        candidate: The circuit under test (measurements are ignored).
        reference: The circuit to compare against.
        zero_qubits: Qubits that start in |0> in every sample (for claims
            that hold only when an ancilla starts in |0>).
        sample_count: Number of random input states.
        seed: Random seed, so results are reproducible.

    Returns:
        float: Estimated fidelity in [0, 1]; 0.0 when the qubit counts differ.

    Raises:
        CircuitAnalysisError: If either circuit cannot be simulated.
    """
    if candidate.num_qubits != reference.num_qubits:
        return 0.0
    random_source = numpy.random.default_rng(seed)
    allowed = _zero_qubit_mask(candidate.num_qubits, zero_qubits)
    overlaps = []
    with _analysis_errors("simulate the circuits on random input states"):
        candidate_unitary = strip_non_unitary_operations(candidate)
        reference_unitary = strip_non_unitary_operations(reference)
        for _ in range(sample_count):
            amplitudes = (
                random_source.normal(size=allowed.size)
                + 1j * random_source.normal(size=allowed.size)
            ) * allowed
            amplitudes /= numpy.linalg.norm(amplitudes)
            input_state = Statevector(amplitudes)
            overlap = numpy.vdot(
                input_state.evolve(reference_unitary).data,
                input_state.evolve(candidate_unitary).data,
            )
            overlaps.append(abs(overlap) ** 2)
    return min(1.0, float(numpy.mean(overlaps)))


def _zero_qubit_mask(
    qubit_count: int,
    zero_qubits: tuple[int, ...],
) -> numpy.ndarray:
    """
    Mark the basis states in which every listed qubit is 0.

    Args:
        qubit_count: Number of qubits.
        zero_qubits: Qubits that must be 0.

    Returns:
        numpy.ndarray: Boolean mask over the 2^n basis states (Qiskit order:
            bit q of the index is qubit q).
    """
    indices = numpy.arange(2**qubit_count)
    mask = numpy.ones(indices.size, dtype=bool)
    for qubit in zero_qubits:
        mask &= (indices >> qubit) & 1 == 0
    return mask


def unitary_fidelity(
    candidate: QuantumCircuit,
    reference: QuantumCircuit
) -> float:
    """
    Compute the process fidelity between two circuits' unitaries.

    Process fidelity ignores global phase, so equivalent circuits
    score 1.0 even when they use different gate decompositions. Circuits
    with more than ``MAX_EXACT_UNITARY_QUBITS`` qubits are compared on
    random input states (``random_state_fidelity``) instead.

    Args:
        candidate: The circuit under test.
        reference: The circuit to compare against.

    Returns:
        float: Fidelity in [0, 1]; 0.0 when the qubit counts differ.

    Raises:
        CircuitAnalysisError: If either unitary cannot be computed.
    """
    if candidate.num_qubits != reference.num_qubits:
        return 0.0

    if candidate.num_qubits > MAX_EXACT_UNITARY_QUBITS:
        return random_state_fidelity(candidate, reference)

    with _analysis_errors("compute the circuit unitaries"):
        fidelity = process_fidelity(
            Operator(strip_non_unitary_operations(candidate)),
            Operator(strip_non_unitary_operations(reference)),
        )

    return min(1.0, float(fidelity))  # Clamp floating-point overshoot.


def compare_circuits(
    candidate: QuantumCircuit,
    reference: QuantumCircuit,
    fidelity_threshold: float,
    reference_description: str = DEFAULT_REFERENCE_DESCRIPTION,
    compare_measurements: bool = False,
) -> CircuitComparison:
    """
    Compare two circuits by unitary fidelity and explain any mismatch.

    The fidelity ignores measurements, so a circuit that measures the wrong
    qubit, or into the wrong classical bit, would still match. With
    ``compare_measurements`` the measurement maps must match too.

    Args:
        candidate: The circuit under test.
        reference: The circuit to compare against.
        fidelity_threshold: Minimum fidelity to count as equivalent.
        reference_description: How to name the reference in difference messages

    Returns:
        CircuitComparison: Fidelity, equivalence and the differences.
    Raises:
        CircuitAnalysisError: If either unitary cannot be computed.
    """
    fidelity = unitary_fidelity(candidate, reference)
    unitary_matches = fidelity >= fidelity_threshold
    measurement_differences = (
        describe_measurement_differences(
            candidate, reference, reference_description
        )
        if compare_measurements else ()
    )
    differences = (
        () if unitary_matches else describe_gate_differences(
            candidate, reference, reference_description
        )
    ) + measurement_differences

    return CircuitComparison(
        fidelity=fidelity,
        is_equivalent=unitary_matches and not measurement_differences,
        differences=differences,
        measurements_match=not measurement_differences,
    )


def measurement_map(circuit: QuantumCircuit) -> tuple[tuple[int, int], ...]:
    """
    List which qubit each measurement reads and which classical bit it fills.

    Classical bits are numbered by position across all registers, so a
    register named ``c`` and one named ``meas`` compare equal.

    Args:
        circuit: The circuit.

    Returns:
        tuple[tuple[int, int], ...]: Sorted (qubit, classical bit) pairs.
    """
    return tuple(sorted(
        (
            circuit.find_bit(instruction.qubits[0]).index,
            circuit.find_bit(instruction.clbits[0]).index,
        )
        for instruction in circuit.data
        if instruction.operation.name == "measure"
    ))


def describe_measurement_differences(
    candidate: QuantumCircuit,
    reference: QuantumCircuit,
    reference_description: str = DEFAULT_REFERENCE_DESCRIPTION,
) -> tuple[str, ...]:
    """
    List measurements that one circuit has and the other lacks.

    Args:
        candidate: The circuit under test.
        reference: The circuit to compare against.
        reference_description: How to name the reference in the messages.

    Returns:
        tuple[str, ...]: One message per differing measurement; empty when
            both circuits measure the same qubits into the same bits.
    """
    candidate_pairs = set(measurement_map(candidate))
    reference_pairs = set(measurement_map(reference))
    return tuple(
        [
            f"Missing from the candidate but present in "
            f"{reference_description}: measure q[{qubit}] into c[{bit}]."
            for qubit, bit in sorted(reference_pairs - candidate_pairs)
        ] + [
            f"Present in the candidate but not in {reference_description}: "
            f"measure q[{qubit}] into c[{bit}]."
            for qubit, bit in sorted(candidate_pairs - reference_pairs)
        ]
    )


def describe_gate_differences(
    candidate: QuantumCircuit,
    reference: QuantumCircuit,
    reference_description: str = DEFAULT_REFERENCE_DESCRIPTION,
) -> tuple[str, ...]:
    """
    List the gates that one circuit has and the other lacks.

    Args:
        candidate: The circuit under test.
        reference: The circuit to compare against.
        reference_description: How to name the reference in the messages.

    Returns:
        tuple[str, ...]: Human-readable differences, at least one entry.
    """
    differences: list[str] = []
    if candidate.num_qubits != reference.num_qubits:
        differences.append(
            f"The candidate uses {candidate.num_qubits} qubits but "
            f"{reference_description} "
            f"uses {reference.num_qubits}."
        )

    candidate_counts = Counter(gate_signatures(candidate))
    reference_counts = Counter(gate_signatures(reference))
    differences.extend(_format_count_differences(
        reference_counts - candidate_counts,
        f"Missing from the candidate but present in {reference_description}",
    ))

    differences.extend(_format_count_differences(
        candidate_counts - reference_counts,
        f"Present in the candidate but not in {reference_description}",
    ))

    if not differences:
        differences.append(
            f"The candidate has the same gates as {reference_description}, "
            "but in a different order."
        )
    return tuple(differences)


def gate_signatures(circuit: QuantumCircuit) -> list[GateSignature]:
    """
    List the signatures of every unitary gate in a circuit, in order.

    Args:
        circuit: The circuit to describe.

    Returns:
        list[GateSignature]: One signature per gate application.
    """
    unitary_circuit = strip_non_unitary_operations(circuit)
    return [
        GateSignature(
            name=instruction.operation.name,
            qubits=tuple(
                unitary_circuit.find_bit(qubit).index
                for qubit in instruction.qubits
            ),
            parameters=tuple(
                _format_parameter(parameter)
                for parameter in instruction.operation.params
            ),
        )

        for instruction in unitary_circuit.data
    ]


def _format_count_differences(
    signature_counts: Counter,
    prefix: str
) -> list[str]:
    """
    Format a multiset of gate signatures as difference messages.

    Args:
        signature_counts: Signatures mapped to how many times they differ.
        prefix: Sentence prefix describing the direction of the difference.

    Returns:
        list[str]: One message per distinct signature, sorted for stable output
    """
    return [
        f"{prefix}: {signature.describe()} (x{count})."
        for signature, count in sorted(signature_counts.items())
    ]


def _format_parameter(parameter: object) -> str:
    """
    Format a gate parameter so equal angles produce equal strings.

    Args:
        parameter: A numeric value or a Qiskit parameter expression.

    Returns:
        str: The rounded number, or the symbolic expression when it is unbound.
    """
    try:
        return f"{float(parameter):.{PARAMETER_SIGNIFICANT_DIGITS}g}"
    except (TypeError, ValueError):
        return str(parameter)  # Unbound symbolic parameters keep their name.

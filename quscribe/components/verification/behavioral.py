"""
Behavioral consistency: test claims stated in the paper by
simulating the circuit.

A model extracts claims (qubit count, ideal measurement distribution,
output state) from the caption and paper text once per figure; each candidate
is then simulated from the all-zeros state and every claim is evaluated
against the simulation.
"""
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from operator import itemgetter
from typing import Any, TypeVar

import numpy
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, state_fidelity

from quscribe.components.figure_context import describe_text_context
from quscribe.components.verification.base import VerificationCheck
from quscribe.core.circuit_analysis import (
    MAX_EXACT_UNITARY_QUBITS,
    simulate_statevector,
    strip_non_unitary_operations,
    subspace_unitary_fidelity,
)
from quscribe.core.conventions import (
    BITSTRING_CONVENTION,
    QUBIT_ORDER_CONVENTION,
    swap_bitstring_endianness,
)
from quscribe.core.gate_library import (
    KNOWN_GATE_NAMES,
    as_qiskit_operator,
    named_gate_matrix,
)
from quscribe.core.models import (
    CheckResult,
    CheckStatus,
    CircuitInput,
    GeneratedCode,
)
from quscribe.core.qasm import load_model_qasm
from quscribe.core.text_extraction import extract_json_object
from quscribe.errors import (
    CircuitAnalysisError,
    QasmParseError,
    ResponseValidationError,
)
from quscribe.llm.base import ChatMessage, MessageRole, VisionLanguageModel
from quscribe.llm.validated_generation import generate_validated

logger = logging.getLogger(__name__)

ValueType = TypeVar("ValueType")

BINARY_DIGITS = frozenset("01")
MAX_DISPLAYED_OUTCOMES = 8
NEGLIGIBLE_PROBABILITY = 1e-9
QASM_HEADER = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
INPUT_FIELDS = ("input", "input_amplitudes", "input_prep_qasm")
QUBIT_INDEX = re.compile(r"q\[(\d+)\]")


CLAIMS_SYSTEM_PROMPT = f"""
You extract testable claims about a quantum circuit from a research paper: from
the caption and text you are given, and from any caption, label or output
state written inside the figure image.

Extract only claims about the ideal, noiseless behavior of the circuit in the
figure. Ignore experimental or hardware results, and statements about
complexity or resources other than the number of qubits. Extract only what
the paper states; never work out the behavior of the circuit yourself.

{BITSTRING_CONVENTION} {QUBIT_ORDER_CONVENTION}

Claim kinds:
    - qubit_count: the number of qubits.
    - probability_distribution: the measurement distribution, over all qubits
    or the listed "qubits".
    - output_state: the output state, with amplitudes over all qubits as
    [real, imaginary] pairs.
    - outcome_probability: the probability of ONE outcome when the paper gives
    only that (e.g. "succeeds with probability 78%").
    - post_selected_state: the state of the other qubits after measuring
    "measured_qubits" and getting "outcome" (e.g. a flag qubit reads 0).
    Give "amplitudes" over the remaining qubits in increasing index order, and
    "probability" if the paper states how often that outcome occurs.
    - implements_gate: the circuit equals a named gate, e.g.
    "this is a Toffoli" or "the QFT". "gate" is one of:
    "{", ".join(KNOWN_GATE_NAMES)}. "qubits" lists the wires the gate acts on,
    controls first (default: all).
    - equivalent_circuit: the figure is an identity, e.g. a gate on the left of
    "=" and its decomposition on the right. "qasm" holds OpenQASM 3 gate
    statements for the LEFT side, on the same wires q[0], q[1], ... as the
    figure. When the paper gives the left side as a matrix, its rows and
    columns follow the bitstring convention above (q[0] is the leftmost bit),
    so check which wire is which before writing gates for it.
For implements_gate and equivalent_circuit, list in "ancilla_zero" any
ancilla qubits the paper says start in |0> (the identity holds only then).

Claims about other input states: probability_distribution, output_state,
outcome_probability and post_selected_state accept an input other than all
zeros, as "input" (a bitstring such as "101") or "input_amplitudes" (like
"amplitudes"). Use this for truth tables ("|a,b,c> maps to |a,b,c xor ab>"),
taking a few rows as separate claims. When the figure itself prepares the
input (X gates, or input labels such as |1> on the wires), that preparation
is part of the circuit: a claim about that input takes no "input" field,
because the circuit already starts from it. Use "input" only for inputs the
circuit receives from outside.


Reply with a single ```json block of the form:
{{"claims": [
    {{"kind": "qubit_count", "description": "...", "value": 3}},
    {{"kind": "probability_distribution", "description": "...",
        "qubits": [0, 1], "probabilities": {{"00": 0.5, "11": 0.5}}}},
    {{"kind": "output_state", "description": "...",
        "amplitudes": {{"000": [0.7071, 0.0], "111": [0.7071, 0.0]}}}},
    {{"kind": "outcome_probability", "description": "...",
        "qubits": [0, 1, 2], "outcome": "011", "probability": 0.781}},
    {{"kind": "post_selected_state", "description": "...",
        "measured_qubits": [3], "outcome": "0",
        "amplitudes": {{"01": [0.7071, 0.0], "10": [0.7071, 0.0]}}}},
    {{"kind": "implements_gate", "description": "...", "gate": "toffoli",
        "qubits": [0, 1, 2]}},
    {{"kind": "equivalent_circuit", "description": "...",
        "qasm": "ccx q[0], q[1], q[2];",
        "ancilla_zero": []}},
    {{"kind": "probability_distribution", "description": "...",
        "input": "110", "probabilities": {{"111": 1.0}}}}
]}}

Omit "qubits" when a claim covers every qubit. Return {{"claims": []}} when
neither the figure nor the text states such a claim.
"""

CLAIMS_INSTRUCTION = (
    "Extract the testable claims about this circuit from the figure, including"
    " any caption or annotation drawn inside it, and from the text below."
)

NO_CLAIMS_WITH_TEXT_SUMMARY = (
    "No testable claims were found in the caption, "
    "the paper text or the figure."
)

NO_CLAIMS_WITHOUT_TEXT_SUMMARY = (
    "No caption or paper text was provided, and the figure "
    "itself states no testable claims."
)


@dataclass(frozen=True)
class ClaimTolerances:
    """How closely the simulation must match each kind of claim.

    Attributes:
        probability_tolerance: Maximum total variation distance for
                                distributions.
        state_fidelity_threshold: Minimum state fidelity for output-state
                                claims.
        unitary_fidelity_threshold: Minimum fidelity for implements_gate and
                            equivalent_circuit claims.
    """

    probability_tolerance: float = 0.05
    state_fidelity_threshold: float = 0.99
    unitary_fidelity_threshold: float = 0.99


@dataclass(frozen=True)
class ClaimOutcome:
    """
    Result of testing one claim.

    Attributes:
        passed: Whether the simulation agrees with the claim.
        message: Explanation, phrased for the repair agent.
    """

    passed: bool
    message: str


@dataclass(frozen=True)
class InitialState:
    """
    The input state a claim is about, when it is not all zeros.

    Exactly one field is set. The state is built only when the circuit's
    qubit count is known, at evaluation time.

    Attributes:
        bitstring: A basis state, q[0] leftmost (e.g. "101").
        amplitudes: Bitstrings mapped to amplitudes, q[0] leftmost.
        prep_qasm: OpenQASM 3 statements that prepare the input from all
            zeros (e.g. "x q[0]; h q[1];"), or a full program.
    """

    bitstring: str | None = None
    amplitudes: tuple[tuple[str, complex], ...] | None = None
    prep_qasm: str | None = None

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "InitialState | None":
        """
        Read the optional input fields of a claim.

        Args:
            payload: The claim entry.

        Returns:
            InitialState | None: The input state, or None for all zeros.

        Raises:
            ResponseValidationError: If more than one input field is given or
                a field is malformed.
        """
        given = [name for name in INPUT_FIELDS if payload.get(name)]
        if not given:
            return None
        if len(given) > 1:
            raise ResponseValidationError(
                f"Give only one of {', '.join(INPUT_FIELDS)}."
            )
        if given[0] == "input":
            bitstring = payload["input"]
            if (
                not isinstance(bitstring, str)
                or not set(bitstring) <= BINARY_DIGITS
            ):
                raise ResponseValidationError(
                    '"input" must be a string of 0s and 1s.'
                )
            return cls(bitstring=bitstring)
        if given[0] == "input_amplitudes":
            amplitudes = _parse_bitstring_mapping(
                payload["input_amplitudes"],
                _parse_amplitude,
                "input_amplitudes",
            )
            _common_bitstring_length(amplitudes)
            return cls(amplitudes=tuple(sorted(amplitudes.items())))
        prep_qasm = payload["input_prep_qasm"]
        if not isinstance(prep_qasm, str):
            raise ResponseValidationError('"input_prep_qasm" must be text.')
        return cls(prep_qasm=prep_qasm)

    def describe(self) -> str:
        """
        Name the input for messages.

        Returns:
            str: For example ``"input |101>"``.
        """
        if self.bitstring is not None:
            return f"input |{self.bitstring}>"
        if self.amplitudes is not None:
            terms = " + ".join(
                f"{_format_complex(amplitude)}|{bitstring}>"
                for bitstring, amplitude in self.amplitudes
            )
            return f"input {terms}"
        return f"input prepared by `{' '.join(self.prep_qasm.split())}`"

    def build(self, qubit_count: int) -> Statevector:
        """
        Build the input state for a circuit with ``qubit_count`` qubits.

        Args:
            qubit_count: The circuit's number of qubits.

        Returns:
            Statevector: The input state, in Qiskit's qubit order.

        Raises:
            CircuitAnalysisError: If the input does not fit the circuit.
        """
        if self.bitstring is not None:
            if len(self.bitstring) != qubit_count:
                raise CircuitAnalysisError(
                    f"the {self.describe()} has {len(self.bitstring)} bits "
                    f"but the circuit has {qubit_count} qubits"
                )
            return Statevector.from_label(
                swap_bitstring_endianness(self.bitstring)
            )
        if self.amplitudes is not None:
            length = len(self.amplitudes[0][0])
            if length != qubit_count:
                raise CircuitAnalysisError(
                    f"the input state covers {length} qubits but the circuit "
                    f"has {qubit_count}"
                )
            vector = numpy.zeros(2**qubit_count, dtype=complex)
            for bitstring, amplitude in self.amplitudes:
                index = int(swap_bitstring_endianness(bitstring), 2)
                vector[index] = amplitude
            return Statevector(vector / numpy.linalg.norm(vector))
        try:
            prep_circuit, _ = load_model_qasm(
                _as_program(self.prep_qasm, qubit_count)
            )
        except QasmParseError as error:
            raise CircuitAnalysisError(
                f"the input preparation is not valid: {error}"
            ) from error
        if prep_circuit.num_qubits != qubit_count:
            raise CircuitAnalysisError(
                f"the input preparation has {prep_circuit.num_qubits} qubits "
                f"but the circuit has {qubit_count}"
            )
        return Statevector(strip_non_unitary_operations(prep_circuit))


@dataclass(frozen=True)
class PaperClaim(ABC):
    """
    A testable statement from the paper about the circuit's ideal behavior.

    Attributes:
        description: The claim as described in the paper.
        initial_state: The input the claim is about; None means all zeros.
            Keyword-only, so subclasses can add fields without defaults.
    """

    description: str
    initial_state: InitialState | None = field(default=None, kw_only=True)

    @classmethod
    @abstractmethod
    def from_payload(
        cls,
        payload: Mapping[str, Any],
        tolerances: ClaimTolerances,
    ) -> "PaperClaim":
        """
        Build a claim from its JSON representation.

        Args:
            payload: One entry of the extracted ``claims`` list.
            tolerances: Matching tolerances to attach to the claim.

        Returns:
            PaperClaim: The validated claim.

        Raises:
            ResponseValidationError: If the payload is malformed.
        """

    def check(self, circuit: QuantumCircuit) -> ClaimOutcome:
        """
        Test the claim on a circuit, simulating its input state if it has one.

        Args:
            circuit: The candidate circuit.

        Returns:
            ClaimOutcome: Whether the claim holds, with an explanation.

        Raises:
            CircuitAnalysisError: If the circuit cannot be simulated.
        """
        return _evaluate_claim(self, circuit, {})


@dataclass(frozen=True)
class StateClaim(PaperClaim):
    """
    A claim tested on the circuit's output state for one input.
    """
    @abstractmethod
    def evaluate(self, statevector: Statevector) -> ClaimOutcome:
        """
        Test the claim against a simulated output state. The caller must
        simulate from ``initial_state``; ``check`` does that for you.

        Args:
            statevector: The candidate's ideal output state.

        Returns:
            ClaimOutcome: Whether the claim holds, with an explanation.
        """


@dataclass(frozen=True)
class CircuitClaim(PaperClaim):
    """
    A claim about the whole operation (its unitary), not one output state.
    """

    @abstractmethod
    def evaluate_circuit(self, circuit: QuantumCircuit) -> ClaimOutcome:
        """
        Test the claim against the candidate circuit.

        Args:
            circuit: The candidate circuit.

        Returns:
            ClaimOutcome: Whether the claim holds, with an explanation.

        Raises:
            CircuitAnalysisError: If the unitary cannot be computed.
        """


@dataclass(frozen=True)
class QubitCountClaim(StateClaim):
    """
    The paper states how many qubits the circuit uses.

    Attributes:
        expected_qubit_count: The stated number of qubits.
    """

    expected_qubit_count: int

    @classmethod
    def from_payload(
        cls,
        payload: Mapping[str, Any],
        tolerances: ClaimTolerances
    ) -> "QubitCountClaim":
        """
        Build the claim from JSON.

        Args:
            payload: The claim entry, with an integer ``value``.
            tolerances: Unused; accepted for a uniform construction interface.

        Returns:
            QubitCountClaim: The validated claim.

        Raises:
            ResponseValidationError: If ``value`` is not a positive integer.
        """
        value = payload.get("value")
        if not _is_integer(value) or value < 1:
            raise ResponseValidationError(
                'A qubit_count claim needs a positive integer "value".'
            )
        return cls(
            description=_description_of(payload),
            expected_qubit_count=value
        )

    def evaluate(self, statevector: Statevector) -> ClaimOutcome:
        """
        Compare the stated and actual qubit counts.

        Args:
            statevector: The candidate's ideal output state.

        Returns:
            ClaimOutcome: Whether the counts agree.
        """
        actual_qubit_count = statevector.num_qubits
        return ClaimOutcome(
            passed=actual_qubit_count == self.expected_qubit_count,
            message=(
                f"{self.description}: the paper states "
                f"{self.expected_qubit_count} qubits "
                f"and the circuit has {actual_qubit_count}."
            ),
        )


@dataclass(frozen=True)
class ProbabilityDistributionClaim(StateClaim):
    """
    The paper states the ideal measurement distribution over some or
    all qubits.

    Attributes:
        probabilities: Bitstrings (first listed qubit leftmost) mapped to
                        probabilities.
        qubit_indices: The measured qubits, or None for all qubits in order.
        tolerance: Maximum total variation distance to pass.
    """

    probabilities: dict[str, float]
    qubit_indices: tuple[int, ...] | None
    tolerance: float

    @classmethod
    def from_payload(
        cls, payload: Mapping[str, Any], tolerances: ClaimTolerances
    ) -> "ProbabilityDistributionClaim":
        """
        Build the claim from JSON.

        Args:
            payload: The claim entry, with ``probabilities`` and optional
                    ``qubits``.
            tolerances: Supplies the distribution tolerance.

        Returns:
            ProbabilityDistributionClaim: The validated claim.

        Raises:
            ResponseValidationError: If the payload is malformed.
        """
        probabilities = _parse_bitstring_mapping(
            payload.get("probabilities"),
            _parse_probability,
            "probabilities"
        )

        qubit_indices = _parse_qubit_indices(payload.get("qubits"))
        if (
            qubit_indices is not None
            and len(qubit_indices) != _common_bitstring_length(probabilities)
        ):
            raise ResponseValidationError(
                'Each bitstring needs one character per qubit listed in '
                '"qubits".'
            )
        return cls(
            description=_description_of(payload),
            probabilities=probabilities,
            qubit_indices=qubit_indices,
            tolerance=tolerances.probability_tolerance,
        )

    def evaluate(self, statevector: Statevector) -> ClaimOutcome:
        """
        Compare the stated distribution with the simulated one.

        Args:
            statevector: The candidate's ideal output state.

        Returns:
            ClaimOutcome: Whether the total variation distance is
                        within tolerance.
        """
        qubit_count = statevector.num_qubits
        qubit_indices = (
            self.qubit_indices
            if self.qubit_indices is not None else tuple(range(qubit_count))
        )

        if any(qubit_index >= qubit_count for qubit_index in qubit_indices):
            return ClaimOutcome(False, (
                f"{self.description}: the claim refers to qubits "
                f"{list(qubit_indices)} but the circuit has only "
                f"{qubit_count} qubits."
            ))

        outcome_length = _common_bitstring_length(self.probabilities)

        if outcome_length != len(qubit_indices):
            return ClaimOutcome(False, (
                f"{self.description}: the claim describes "
                f"{outcome_length}-qubit outcomes but the circuit "
                f"has {qubit_count} qubits."
            ))

        simulated = _simulated_distribution(statevector, qubit_indices)
        outcomes = set(simulated) | set(self.probabilities)
        distance = 0.5 * sum(
            abs(
                simulated.get(outcome, 0.0)
                - self.probabilities.get(outcome, 0.0)
            )
            for outcome in outcomes
        )
        return ClaimOutcome(
            passed=distance <= self.tolerance,
            message=(
                f"{self.description}: the paper gives "
                f"{_format_distribution(self.probabilities)} and "
                f"simulation gives {_format_distribution(simulated)} "
                f"(total variation distance {distance:.3f}, "
                f"tolerance {self.tolerance:g})."
            ),
        )


@dataclass(frozen=True)
class OutputStateClaim(StateClaim):
    """
    The paper states the ideal output state of the circuit.

    Attributes:
        amplitudes: Bitstrings (q[0] leftmost) mapped to amplitudes;
                    normalized on use.
        fidelity_threshold: Minimum state fidelity to pass.
    """

    amplitudes: dict[str, complex]
    fidelity_threshold: float

    @classmethod
    def from_payload(
        cls,
        payload: Mapping[str, Any],
        tolerances: ClaimTolerances
    ) -> "OutputStateClaim":
        """
        Build the claim from JSON.

        Args:
            payload: The claim entry, with ``amplitudes`` over all qubits.
            tolerances: Supplies the state fidelity threshold.

        Returns:
            OutputStateClaim: The validated claim.

        Raises:
            ResponseValidationError: If the payload is malformed or all
                                    amplitudes are zero.
        """
        amplitudes = _parse_bitstring_mapping(
            payload.get("amplitudes"),
            _parse_amplitude,
            "amplitudes"
        )
        _common_bitstring_length(amplitudes)
        if all(amplitude == 0 for amplitude in amplitudes.values()):
            raise ResponseValidationError(
                "An output_state claim needs at least one non-zero amplitude.")

        return cls(
            description=_description_of(payload),
            amplitudes=amplitudes,
            fidelity_threshold=tolerances.state_fidelity_threshold,
        )

    def evaluate(self, statevector: Statevector) -> ClaimOutcome:
        """
        Compare the stated state with the simulated state
        (global phase ignored).

        Args:
            statevector: The candidate's ideal output state.

        Returns:
            ClaimOutcome: Whether the state fidelity meets the threshold.
        """
        qubit_count = statevector.num_qubits
        state_length = _common_bitstring_length(self.amplitudes)
        if state_length != qubit_count:
            return ClaimOutcome(False, (
                f"{self.description}: the stated state covers {state_length} "
                f"qubits but the circuit has {qubit_count}."
            ))

        claimed_vector = numpy.zeros(2**qubit_count, dtype=complex)
        for bitstring, amplitude in self.amplitudes.items():
            # Statevector indices follow Qiskit's order,
            # where q[0] is the rightmost bit.
            index = int(swap_bitstring_endianness(bitstring), 2)
            claimed_vector[index] = amplitude

        claimed_vector /= numpy.linalg.norm(claimed_vector)
        fidelity = state_fidelity(Statevector(claimed_vector), statevector)
        return ClaimOutcome(
            passed=fidelity >= self.fidelity_threshold,
            message=(
                f"{self.description}: the stated and simulated output states "
                f"have fidelity "
                f"{fidelity:.4f} (threshold {self.fidelity_threshold:g})."
            ),
        )


@dataclass(frozen=True)
class OutcomeProbabilityClaim(StateClaim):
    """
    The paper states the probability of a single outcome, e.g. a success rate.

    A full distribution claim would be wrong here: the paper says nothing
    about how the remaining probability is spread.

    Attributes:
        outcome: The bitstring, first listed qubit leftmost.
        probability: The stated probability.
        qubit_indices: The measured qubits, or None for all qubits in order.
        tolerance: Maximum absolute difference to pass.
    """

    outcome: str
    probability: float
    qubit_indices: tuple[int, ...] | None
    tolerance: float

    @classmethod
    def from_payload(
        cls, payload: Mapping[str, Any], tolerances: ClaimTolerances
    ) -> "OutcomeProbabilityClaim":
        """
        Build the claim from JSON.

        Args:
            payload: The claim entry, with ``outcome``, ``probability`` and
                optional ``qubits``.
            tolerances: Supplies the probability tolerance.

        Returns:
            OutcomeProbabilityClaim: The validated claim.

        Raises:
            ResponseValidationError: If the payload is malformed.
        """
        outcome = payload.get("outcome")
        if (
            not isinstance(outcome, str)
            or not outcome
            or not set(outcome) <= BINARY_DIGITS
        ):
            raise ResponseValidationError(
                'An outcome_probability claim needs an "outcome" of 0s and 1s.'
            )
        qubit_indices = _parse_qubit_indices(payload.get("qubits"))
        if qubit_indices is not None and len(qubit_indices) != len(outcome):
            raise ResponseValidationError(
                '"outcome" needs one character per qubit listed in "qubits".'
            )
        return cls(
            description=_description_of(payload),
            outcome=outcome,
            probability=_parse_probability(payload.get("probability")),
            qubit_indices=qubit_indices,
            tolerance=tolerances.probability_tolerance,
        )

    def evaluate(self, statevector: Statevector) -> ClaimOutcome:
        """
        Compare the stated and simulated probability of the outcome.

        Args:
            statevector: The candidate's ideal output state.

        Returns:
            ClaimOutcome: Whether the difference is within tolerance.
        """
        qubit_count = statevector.num_qubits
        qubit_indices = self.qubit_indices or tuple(range(qubit_count))
        if (
            len(qubit_indices) != len(self.outcome)
            or max(qubit_indices) >= qubit_count
        ):
            return ClaimOutcome(False, (
                f"{self.description}: the claim is about outcome "
                f"{self.outcome} on qubits {list(qubit_indices)}, which does "
                f"not fit a {qubit_count}-qubit circuit."
            ))
        simulated = _simulated_distribution(statevector, qubit_indices).get(
            self.outcome, 0.0
        )
        return ClaimOutcome(
            passed=abs(simulated - self.probability) <= self.tolerance,
            message=(
                f"{self.description}: the paper gives P({self.outcome}) = "
                f"{self.probability:.3f} and simulation gives "
                f"{simulated:.3f} (tolerance {self.tolerance:g})."
            ),
        )


@dataclass(frozen=True)
class PostSelectedStateClaim(StateClaim):
    """
    The paper states the state left on the other qubits after measuring some
    qubits and getting a given outcome (e.g. a flag qubit reads 0).

    Attributes:
        measured_qubits: The qubits that are measured.
        outcome: Their outcome, first listed qubit leftmost.
        amplitudes: The claimed state of the remaining qubits, in increasing
            index order, leftmost first.
        probability: The stated probability of the outcome, if any.
        fidelity_threshold: Minimum state fidelity to pass.
        probability_tolerance: Maximum absolute difference for ``probability``.
    """

    measured_qubits: tuple[int, ...]
    outcome: str
    amplitudes: dict[str, complex]
    probability: float | None
    fidelity_threshold: float
    probability_tolerance: float

    @classmethod
    def from_payload(
        cls, payload: Mapping[str, Any], tolerances: ClaimTolerances
    ) -> "PostSelectedStateClaim":
        """
        Build the claim from JSON.

        Args:
            payload: The claim entry, with ``measured_qubits``, ``outcome``,
                ``amplitudes`` and optional ``probability``.
            tolerances: Supplies the fidelity and probability tolerances.

        Returns:
            PostSelectedStateClaim: The validated claim.

        Raises:
            ResponseValidationError: If the payload is malformed.
        """
        measured_qubits = _parse_qubit_indices(payload.get("measured_qubits"))
        outcome = payload.get("outcome")
        if measured_qubits is None or not isinstance(outcome, str) or (
            len(outcome) != len(measured_qubits)
            or not set(outcome) <= BINARY_DIGITS
        ):
            raise ResponseValidationError(
                'A post_selected_state claim needs "measured_qubits" and an '
                '"outcome" with one 0 or 1 per measured qubit.'
            )
        amplitudes = _parse_bitstring_mapping(
            payload.get("amplitudes"), _parse_amplitude, "amplitudes"
        )
        _common_bitstring_length(amplitudes)
        raw_probability = payload.get("probability")
        return cls(
            description=_description_of(payload),
            measured_qubits=measured_qubits,
            outcome=outcome,
            amplitudes=amplitudes,
            probability=(
                None if raw_probability is None
                else _parse_probability(raw_probability)
            ),
            fidelity_threshold=tolerances.state_fidelity_threshold,
            probability_tolerance=tolerances.probability_tolerance,
        )

    def evaluate(self, statevector: Statevector) -> ClaimOutcome:
        """
        Project onto the outcome and compare the remaining state.

        Args:
            statevector: The candidate's ideal output state.

        Returns:
            ClaimOutcome: Whether the post-measurement state (and the
                outcome's probability, if stated) match.
        """
        qubit_count = statevector.num_qubits
        remaining = [
            qubit for qubit in range(qubit_count)
            if qubit not in self.measured_qubits
        ]
        state_length = _common_bitstring_length(self.amplitudes)
        if (
            max(self.measured_qubits) >= qubit_count
            or state_length != len(remaining)
        ):
            return ClaimOutcome(False, (
                f"{self.description}: the claim measures qubits "
                f"{list(self.measured_qubits)} and describes {state_length} "
                f"remaining qubits, which does not fit a {qubit_count}-qubit "
                f"circuit."
            ))
        # Make axis q of this array qubit q (Qiskit stores q[0] last).
        amplitudes = statevector.data.reshape([2] * qubit_count)
        amplitudes = numpy.transpose(
            amplitudes, list(range(qubit_count))[::-1]
        )
        index = [slice(None)] * qubit_count
        for qubit, bit in zip(self.measured_qubits, self.outcome, strict=True):
            index[qubit] = int(bit)
        projected = amplitudes[tuple(index)].reshape(-1)
        probability = float(numpy.vdot(projected, projected).real)
        if probability < NEGLIGIBLE_PROBABILITY:
            return ClaimOutcome(False, (
                f"{self.description}: outcome {self.outcome} on qubits "
                f"{list(self.measured_qubits)} never occurs in simulation."
            ))
        claimed = numpy.zeros(2 ** len(remaining), dtype=complex)
        for bitstring, amplitude in self.amplitudes.items():
            claimed[int(bitstring, 2)] = amplitude
        fidelity = float(
            abs(numpy.vdot(claimed, projected)) ** 2
            / (numpy.vdot(claimed, claimed).real * probability)
        )
        probability_ok = (
            self.probability is None
            or abs(probability - self.probability)
            <= self.probability_tolerance
        )
        stated = (
            "" if self.probability is None
            else f" The paper gives probability {self.probability:.3f}."
        )
        return ClaimOutcome(
            passed=fidelity >= self.fidelity_threshold and probability_ok,
            message=(
                f"{self.description}: after measuring {self.outcome} on "
                f"qubits {list(self.measured_qubits)} (probability "
                f"{probability:.3f} "
                f"in simulation), the remaining state has fidelity "
                f"{fidelity:.4f} with the stated state (threshold "
                f"{self.fidelity_threshold:g}).{stated}"
            ),
        )


@dataclass(frozen=True)
class ImplementsGateClaim(CircuitClaim):
    """
    The paper states that the circuit implements a named gate, such as a
    Toffoli or the QFT.

    Attributes:
        gate_name: The gate's name as given.
        gate_qubits: The wires the gate acts on, controls first; None means
            every qubit in order.
        ancilla_zero_qubits: Qubits that start in |0> (claim holds only then).
        fidelity_threshold: Minimum fidelity to pass.
    """

    gate_name: str
    gate_qubits: tuple[int, ...] | None
    ancilla_zero_qubits: tuple[int, ...]
    fidelity_threshold: float

    @classmethod
    def from_payload(
        cls, payload: Mapping[str, Any], tolerances: ClaimTolerances
    ) -> "ImplementsGateClaim":
        """
        Build the claim from JSON.

        Args:
            payload: The claim entry, with ``gate`` and optional ``qubits``
                and ``ancilla_zero``.
            tolerances: Supplies the unitary fidelity threshold.

        Returns:
            ImplementsGateClaim: The validated claim.

        Raises:
            ResponseValidationError: If the payload is malformed or the gate
                name is unknown.
        """
        gate_name = payload.get("gate")
        if not isinstance(gate_name, str) or not gate_name.strip():
            raise ResponseValidationError(
                'An implements_gate claim needs a "gate" name.'
            )
        gate_qubits = _parse_qubit_indices(payload.get("qubits"))
        if gate_qubits is not None:
            named_gate_matrix(gate_name, len(gate_qubits))  # Validate early.
        return cls(
            description=_description_of(payload),
            gate_name=gate_name,
            gate_qubits=gate_qubits,
            ancilla_zero_qubits=_parse_ancilla_qubits(
                payload.get("ancilla_zero")),
            fidelity_threshold=tolerances.unitary_fidelity_threshold,
        )

    def evaluate_circuit(self, circuit: QuantumCircuit) -> ClaimOutcome:
        """
        Compare the candidate's unitary with the named gate.

        Args:
            circuit: The candidate circuit.

        Returns:
            ClaimOutcome: Whether the fidelity meets the threshold.
        """
        qubit_count = circuit.num_qubits
        gate_qubits = self.gate_qubits or tuple(range(qubit_count))
        if max(gate_qubits) >= qubit_count:
            return ClaimOutcome(False, (
                f"{self.description}: the {self.gate_name} acts on qubits "
                f"{list(gate_qubits)} but the circuit has {qubit_count}."
            ))
        if len(gate_qubits) > MAX_EXACT_UNITARY_QUBITS:
            return ClaimOutcome(False, (
                f"{self.description}: a {len(gate_qubits)}-qubit "
                f"{self.gate_name} is too large to build as a matrix "
                f"(limit {MAX_EXACT_UNITARY_QUBITS} qubits)."
            ))
        try:
            gate_operator = as_qiskit_operator(
                named_gate_matrix(self.gate_name, len(gate_qubits))
            )
        except ResponseValidationError as error:
            return ClaimOutcome(False, f"{self.description}: {error}")
        target = QuantumCircuit(qubit_count)
        target.unitary(gate_operator, list(gate_qubits))
        fidelity = subspace_unitary_fidelity(
            circuit, target, self.ancilla_zero_qubits
        )
        condition = (
            f" for inputs with qubits {list(self.ancilla_zero_qubits)} in |0>"
            if self.ancilla_zero_qubits else ""
        )
        return ClaimOutcome(
            passed=fidelity >= self.fidelity_threshold,
            message=(
                f"{self.description}: the circuit's unitary has fidelity "
                f"{fidelity:.4f} with {self.gate_name} on qubits "
                f"{list(gate_qubits)}{condition} (threshold "
                f"{self.fidelity_threshold:g})."
            ),
        )


@dataclass(frozen=True)
class EquivalentCircuitClaim(CircuitClaim):
    """
    The figure is an identity: the drawn circuit equals another circuit,
    usually the left-hand side of "=".

    Attributes:
        qasm: The claimed-equal circuit: OpenQASM 3 gate statements on
            q[0], q[1], ... or a full program.
        ancilla_zero_qubits: Qubits that start in |0> (claim holds only then).
        fidelity_threshold: Minimum fidelity to pass.
    """

    qasm: str
    ancilla_zero_qubits: tuple[int, ...]
    fidelity_threshold: float

    @classmethod
    def from_payload(
        cls, payload: Mapping[str, Any], tolerances: ClaimTolerances
    ) -> "EquivalentCircuitClaim":
        """
        Build the claim from JSON; the program is parsed now, so a broken one
        is sent back to the model.

        Args:
            payload: The claim entry, with ``qasm`` and optional
                ``ancilla_zero``.
            tolerances: Supplies the unitary fidelity threshold.

        Returns:
            EquivalentCircuitClaim: The validated claim.

        Raises:
            ResponseValidationError: If the program is missing or invalid.
        """
        qasm = payload.get("qasm")
        if not isinstance(qasm, str) or not qasm.strip():
            raise ResponseValidationError(
                'An equivalent_circuit claim needs a "qasm" program.'
            )
        try:
            load_model_qasm(_as_program(qasm, _highest_qubit(qasm) + 1))
        except QasmParseError as error:
            raise ResponseValidationError(
                'The "qasm" of an equivalent_circuit claim is invalid: '
                f"{error}"
            ) from error
        return cls(
            description=_description_of(payload),
            qasm=qasm,
            ancilla_zero_qubits=_parse_ancilla_qubits(
                payload.get("ancilla_zero")),
            fidelity_threshold=tolerances.unitary_fidelity_threshold,
        )

    def evaluate_circuit(self, circuit: QuantumCircuit) -> ClaimOutcome:
        """
        Compare the candidate's unitary with the claimed-equal circuit.

        Args:
            circuit: The candidate circuit.

        Returns:
            ClaimOutcome: Whether the fidelity meets the threshold.
        """
        claimed_circuit, _ = load_model_qasm(
            _as_program(self.qasm, circuit.num_qubits)
        )
        if claimed_circuit.num_qubits != circuit.num_qubits:
            return ClaimOutcome(False, (
                f"{self.description}: the claimed-equal circuit has "
                f"{claimed_circuit.num_qubits} qubits but the circuit has "
                f"{circuit.num_qubits}."
            ))
        fidelity = subspace_unitary_fidelity(
            circuit,
            claimed_circuit,
            self.ancilla_zero_qubits
        )
        condition = (
            f" for inputs with qubits {list(self.ancilla_zero_qubits)} in |0>"
            if self.ancilla_zero_qubits else ""
        )
        return ClaimOutcome(
            passed=fidelity >= self.fidelity_threshold,
            message=(
                f"{self.description}: the circuit has fidelity {fidelity:.4f} "
                f"with the claimed-equal circuit{condition} (threshold "
                f"{self.fidelity_threshold:g})."
            ),
        )


CLAIM_TYPES: dict[str, type[PaperClaim]] = {
    "qubit_count": QubitCountClaim,
    "probability_distribution": ProbabilityDistributionClaim,
    "output_state": OutputStateClaim,
    "outcome_probability": OutcomeProbabilityClaim,
    "post_selected_state": PostSelectedStateClaim,
    "implements_gate": ImplementsGateClaim,
    "equivalent_circuit": EquivalentCircuitClaim,
}


def parse_claims(
    response_text: str,
    tolerances: ClaimTolerances
) -> tuple[PaperClaim, ...]:
    """
    Validate and parse the claim-extraction reply.

    Args:
        response_text: The raw model response containing a JSON ``claims`` list
        tolerances: Matching tolerances to attach to every claim.

    Returns:
        tuple[PaperClaim, ...]: The supported claims; unknown kinds are skipped

    Raises:
        ResponseValidationError: If the reply or a supported claim is malformed
    """
    raw_claims = extract_json_object(response_text).get("claims")
    if not isinstance(raw_claims, list):
        raise ResponseValidationError('The JSON must contain a "claims" list.')
    return claims_from_payloads(raw_claims, tolerances)


def claims_from_payloads(
    raw_claims: Sequence[object],
    tolerances: ClaimTolerances,
) -> tuple[PaperClaim, ...]:
    """
    Validate claim entries, from a model reply or from benchmark metadata.

    Args:
        raw_claims: The claim entries (JSON objects).
        tolerances: Matching tolerances to attach to every claim.

    Returns:
        tuple[PaperClaim, ...]: The supported claims; unknown kinds are skipped

    Raises:
        ResponseValidationError: If a supported claim is malformed, or an
            input state is given for a claim that cannot use one.
    """
    claims: list[PaperClaim] = []

    for raw_claim in raw_claims:
        if not isinstance(raw_claim, dict):
            raise ResponseValidationError("Each claim must be a JSON object.")

        claim_type = CLAIM_TYPES.get(raw_claim.get("kind"))
        if claim_type is None:
            logger.info(
                "Ignoring unsupported claim kind %r", raw_claim.get("kind")
            )
            continue

        claim = claim_type.from_payload(raw_claim, tolerances)
        initial_state = InitialState.from_payload(raw_claim)
        if initial_state is not None:
            if not isinstance(claim, StateClaim) or isinstance(
                claim, QubitCountClaim
            ):
                raise ResponseValidationError(
                    f'A {raw_claim.get("kind")} claim cannot take an input '
                    "state; it is about the whole circuit."
                )
            claim = replace(claim, initial_state=initial_state)
        claims.append(claim)

    return tuple(claims)


class PaperClaimExtractor:
    """
    Extracts testable claims from a figure's caption and paper text.
    """

    def __init__(
        self,
        model: VisionLanguageModel,
        tolerances: ClaimTolerances,
        max_attempts: int
    ) -> None:
        """
        Create an extractor.

        Args:
            model: The model that reads the text.
            tolerances: Matching tolerances attached to extracted claims.
            max_attempts: Model calls allowed per extraction.
        """
        self._model = model
        self._tolerances = tolerances
        self._max_attempts = max_attempts

    def extract(self, circuit_input: CircuitInput) -> tuple[PaperClaim, ...]:
        """
        Extract claims from the figure image, its caption and the paper text.

        The figure is always sent, because screenshots from papers often
        include the caption or annotations such as the expected output state.

        Args:
            circuit_input: The figure and its accompanying text.

        Returns:
            tuple[PaperClaim, ...]: The extracted claims, possibly empty.

        Raises:
            GenerationFailedError: If the model gives no valid claim list.
        """
        if not circuit_input.has_text_context:
            return ()
        text_context = describe_text_context(
            circuit_input,
            include_text_context=True,
        )
        message = ChatMessage(
            role=MessageRole.USER,
            text=(f"{CLAIMS_INSTRUCTION}\n\n{text_context}"),
            # Figures often carry output labels such as |W3> or 1/sqrt2(...).
            images=(circuit_input.figure,),
        )
        return generate_validated(
            self._model,
            CLAIMS_SYSTEM_PROMPT,
            message,
            partial(parse_claims, tolerances=self._tolerances),
            self._max_attempts,
        )


CLAIM_HOLDS = "✓ holds:"
CLAIM_FAILS = "✗ fails:"


class PaperClaimsCheck(VerificationCheck):
    """
    Simulates the candidate and tests every claim extracted from the paper.
    """

    name = "behavioral: paper claims"

    def __init__(
        self,
        claim_extractor: PaperClaimExtractor,
        circuit_input: CircuitInput,
        use_text_context: bool,
        fixed_claims: tuple[PaperClaim, ...] | None = None,
    ) -> None:
        """
        Create the check.

        Args:
            claim_extractor: Extracts claims from the figure and its text.
            circuit_input: The figure and its accompanying text.
            use_text_context: False disables the check (image-only ablation).
            fixed_claims: Claims to test instead of extracting them, e.g. the
                hand-checked claims in benchmark metadata (gold-claims
                ablation); None extracts them with the model.
        """
        self._claim_extractor = claim_extractor
        self._circuit_input = circuit_input
        self._use_text_context = use_text_context
        self._fixed_claims = fixed_claims

    @cached_property
    def claims(self) -> tuple[PaperClaim, ...]:
        """
        Extract the claims once; later repair iterations reuse them.

        Args:
            None.

        Returns:
            tuple[PaperClaim, ...]: The extracted claims.

        Raises:
            GenerationFailedError: If extraction fails (retried on the
                next run).
        """
        if self._fixed_claims is not None:
            return self._fixed_claims
        return self._claim_extractor.extract(self._circuit_input)

    def run(self, candidate: GeneratedCode) -> CheckResult:
        """
        Test every claim against the candidate's simulated output.

        Args:
            candidate: The generated code and its circuit.

        Returns:
            CheckResult: SKIPPED without claims, otherwise PASSED or FAILED.

        Raises:
            CircuitAnalysisError: If the candidate cannot be simulated.
        """
        if not self._use_text_context:
            return CheckResult(
                self.name,
                CheckStatus.SKIPPED,
                "Text context is disabled, so no claims were tested.",
            )
        if not self.claims:
            summary = (
                NO_CLAIMS_WITH_TEXT_SUMMARY if
                self._circuit_input.has_text_context else
                NO_CLAIMS_WITHOUT_TEXT_SUMMARY
            )
            return CheckResult(
                self.name,
                CheckStatus.SKIPPED,
                summary
            )

        statevectors: dict[InitialState | None, Statevector] = {}
        outcomes = [
            _evaluate_claim(claim, candidate.circuit, statevectors)
            for claim in self.claims
        ]
        failures = tuple(
            outcome.message for outcome in outcomes if not outcome.passed
        )
        evidence = tuple(
            f"{CLAIM_HOLDS if outcome.passed else CLAIM_FAILS} "
            f"{outcome.message}"
            for outcome in outcomes
        )

        if failures:
            return CheckResult(
                self.name,
                CheckStatus.FAILED,
                f"{len(failures)} of {len(outcomes)} paper claims failed.",
                failures,
                evidence
            )

        return CheckResult(
            self.name,
            CheckStatus.PASSED,
            f"All {len(outcomes)} paper claims hold in simulation.",
            evidence=evidence,
        )


def _evaluate_claim(
    claim: PaperClaim,
    circuit: QuantumCircuit,
    statevectors: dict[InitialState | None, Statevector],
) -> ClaimOutcome:
    """
    Evaluate one claim, simulating each distinct input state only once.

    Args:
        claim: The claim to test.
        circuit: The candidate circuit.
        statevectors: Cache of output states by input state.

    Returns:
        ClaimOutcome: The outcome; an input that does not fit the circuit
            counts as a failed claim, not an error.

    Raises:
        CircuitAnalysisError: If the circuit cannot be simulated.
    """
    if isinstance(claim, CircuitClaim):
        return claim.evaluate_circuit(circuit)
    initial_state = claim.initial_state
    if initial_state not in statevectors:
        try:
            statevectors[initial_state] = simulate_statevector(
                circuit,
                (
                    initial_state.build(circuit.num_qubits)
                    if initial_state else None
                ),
            )
        except CircuitAnalysisError as error:
            if initial_state is None:
                raise
            return ClaimOutcome(False, f"{claim.description}: {error}.")
    outcome = claim.evaluate(statevectors[initial_state])
    if initial_state is None:
        return outcome
    return ClaimOutcome(
        outcome.passed, f"{outcome.message} [{initial_state.describe()}]"
    )


def _as_program(qasm: str, qubit_count: int) -> str:
    """
    Wrap bare OpenQASM 3 statements into a program on ``qubit_count`` qubits;
    a full program (with an OPENQASM line) is returned unchanged.

    Args:
        qasm: Gate statements such as "x q[0]; cx q[0], q[1];", or a program.
        qubit_count: Qubits to declare for bare statements.

    Returns:
        str: A complete OpenQASM 3 program.
    """
    if "OPENQASM" in qasm:
        return qasm
    return f"{QASM_HEADER}qubit[{qubit_count}] q;\n{qasm}"


def _highest_qubit(qasm: str) -> int:
    """
    Find the largest qubit index used in OpenQASM text.

    Args:
        qasm: OpenQASM 3 statements or a program.

    Returns:
        int: The largest index in any q[i], or 0 if there is none.
    """
    return max((int(index) for index in QUBIT_INDEX.findall(qasm)), default=0)


def _format_complex(value: complex) -> str:
    """
    Format an amplitude compactly for messages.

    Args:
        value: The amplitude.

    Returns:
        str: For example ``"0.707"`` or ``"(0.5-0.5j)"``.
    """
    if abs(value.imag) < 1e-9:
        return f"{value.real:.3g}"
    return f"({value.real:.3g}{value.imag:+.3g}j)"


def _is_number(value: object) -> bool:
    """
    Report whether a JSON value is a real number (booleans excluded).

    Args:
        value: The value to test.

    Returns:
        bool: True for ints and floats that are not booleans.
    """
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_ancilla_qubits(raw_indices: object) -> tuple[int, ...]:
    """
    Validate the optional ``ancilla_zero`` list; missing or empty means none.

    Args:
        raw_indices: The JSON value to validate, or None.

    Returns:
        tuple[int, ...]: The ancilla qubits, possibly empty.

    Raises:
        ResponseValidationError: If the list holds invalid indices.
    """
    if raw_indices is None or raw_indices == []:
        return ()
    return _parse_qubit_indices(raw_indices)


def _is_integer(value: object) -> bool:
    """
    Report whether a JSON value is an integer (booleans excluded).

    Args:
        value: The value to test.

    Returns:
        bool: True for ints that are not booleans.
    """
    return isinstance(value, int) and not isinstance(value, bool)


def _description_of(payload: Mapping[str, Any]) -> str:
    """
    Return a claim's description, falling back to its kind.

    Args:
        payload: The claim entry.

    Returns:
        str: A non-empty description.
    """
    description = payload.get("description")
    if isinstance(description, str) and description.strip():
        return description.strip()

    return f"Paper claim ({payload.get('kind')})"


def _parse_bitstring_mapping(
    raw_mapping: object,
    parse_value: Callable[[object], ValueType],
    field_name: str
) -> dict[str, ValueType]:
    """
    Validate a JSON object keyed by bitstrings and parse its values.

    Args:
        raw_mapping: The JSON value to validate.
        parse_value: Parses and validates one value.
        field_name: The JSON field name, used in error messages.

    Returns:
        dict[str, ValueType]: The validated mapping.

    Raises:
        ResponseValidationError: If the mapping, a key or a value is invalid.
    """
    if not isinstance(raw_mapping, dict) or not raw_mapping:
        raise ResponseValidationError(
            f'"{field_name}" must be a non-empty object keyed by bitstrings.'
        )

    parsed: dict[str, ValueType] = {}

    for bitstring, raw_value in raw_mapping.items():
        if not bitstring or not set(bitstring) <= BINARY_DIGITS:
            raise ResponseValidationError(
                f'"{bitstring}" in "{field_name}" is not a string of 0s and 1s'
            )
        parsed[bitstring] = parse_value(raw_value)

    return parsed


def _parse_probability(raw_value: object) -> float:
    """
    Validate a probability.

    Args:
        raw_value: The JSON value to validate.

    Returns:
        float: The probability.

    Raises:
        ResponseValidationError: If the value is not a number in [0, 1].
    """
    if not _is_number(raw_value) or not 0.0 <= raw_value <= 1.0:
        raise ResponseValidationError(
            f"Probability {raw_value!r} must be a number between 0 and 1."
        )

    return float(raw_value)


def _parse_amplitude(raw_value: object) -> complex:
    """
    Validate an amplitude given as a number or a [real, imaginary] pair.

    Args:
        raw_value: The JSON value to validate.

    Returns:
        complex: The amplitude.

    Raises:
        ResponseValidationError: If the value has neither accepted form.
    """
    if _is_number(raw_value):
        return complex(raw_value)

    if (
        isinstance(raw_value, list) and
        len(raw_value) == 2 and
        all(_is_number(part) for part in raw_value)
    ):
        return complex(raw_value[0], raw_value[1])

    raise ResponseValidationError(
        f"Amplitude {raw_value!r} must be a number or a [real, imaginary] pair"
    )


def _parse_qubit_indices(raw_indices: object) -> tuple[int, ...] | None:
    """
    Validate an optional list of distinct, non-negative qubit indices.

    Args:
        raw_indices: The JSON value to validate, or None.

    Returns:
        tuple[int, ...] | None: The indices, or None when absent.

    Raises:
        ResponseValidationError: If the list is empty, repeats or holds
                                invalid indices.
    """
    if raw_indices is None:
        return None
    is_valid = (
        isinstance(raw_indices, list) and bool(raw_indices) and
        all(
            _is_integer(qubit_index) and qubit_index >= 0
            for qubit_index in raw_indices
        ) and len(set(raw_indices)) == len(raw_indices)
    )

    if not is_valid:
        raise ResponseValidationError(
            '"qubits" must be a list of distinct, non-negative qubit indices.'
        )

    return tuple(raw_indices)


def _common_bitstring_length(mapping: Mapping[str, object]) -> int:
    """
    Return the shared length of a mapping's bitstring keys.

    Args:
        mapping: A mapping keyed by bitstrings.

    Returns:
        int: The common key length.

    Raises:
        ResponseValidationError: If the keys have different lengths.
    """
    lengths = {len(bitstring) for bitstring in mapping}
    if len(lengths) != 1:
        raise ResponseValidationError(
            "All bitstrings in a claim must have the same length."
        )
    return lengths.pop()


def _simulated_distribution(
    statevector: Statevector,
    qubit_indices: tuple[int, ...]
) -> dict[str, float]:
    """
    Compute the ideal measurement distribution in the conventional bit order.

    Args:
        statevector: The simulated output state.
        qubit_indices: The measured qubits; the first is leftmost in
                        each bitstring.

    Returns:
        dict[str, float]: Bitstrings mapped to non-negligible probabilities.
    """
    # Qiskit puts qargs[0] in the rightmost position, so reverse every key.
    qiskit_distribution = statevector.probabilities_dict(
        qargs=list(qubit_indices)
    )

    return {
        swap_bitstring_endianness(outcome): float(probability)
        for outcome, probability in qiskit_distribution.items()
        if probability > NEGLIGIBLE_PROBABILITY
    }


def _format_distribution(distribution: Mapping[str, float]) -> str:
    """
    Format the most likely outcomes of a distribution compactly.

    Args:
        distribution: Bitstrings mapped to probabilities.

    Returns:
        str: For example ``"{00: 0.500, 11: 0.500}"``.
    """
    top_outcomes = sorted(
        distribution.items(),
        key=itemgetter(1),
        reverse=True
    )[:MAX_DISPLAYED_OUTCOMES]

    return (
        "{"
        + ", ".join(
            f"{outcome}: {probability:.3f}"
            for outcome, probability in top_outcomes
        )
        + "}"
    )

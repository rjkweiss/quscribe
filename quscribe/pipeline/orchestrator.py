"""
The QuScribe pipeline: parse, generate, verify, and repair until verified or
out of budget.
"""

import logging
import time
from dataclasses import dataclass, replace

from quscribe.components.generator import CodeGenerator
from quscribe.components.parser import DiagramParser
from quscribe.components.repair import RepairAgent
from quscribe.components.verification.base import VerificationSuite, Verifier
from quscribe.core.circuit_analysis import compare_circuits
from quscribe.core.models import (
    CircuitInput,
    GeneratedCode,
    ParsedCircuit,
    PipelineResult,
    RepairStep,
    TrustLabel,
    VerificationReport,
)
from quscribe.core.usage import UsageTracker
from quscribe.errors import (
    CircuitAnalysisError,
    QuScribeError,
    UnderspecifiedCircuitError,
)

logger = logging.getLogger(__name__)

DEFAULT_FIDELITY_THRESHOLD = 0.99


@dataclass(frozen=True)
class _Candidate:
    """
    A transcription, the code generated from it, and that code's
    verification report.

    Keeping the three together guarantees a result never mixes a new
    transcription with code or a report from an older one.

    Attributes:
        parsed: The transcription.
        generated: The code generated from the transcription.
        report: The verification report for the code.
    """

    parsed: ParsedCircuit
    generated: GeneratedCode
    report: VerificationReport


class QuScribePipeline:
    """
    Orchestrates the four components for one figure at a time.
    """

    def __init__(
        self,
        parser: DiagramParser,
        generator: CodeGenerator,
        verifier: Verifier,
        repair_agent: RepairAgent,
        max_repair_iterations: int,
        usage_tracker: UsageTracker,
        fidelity_threshold: float = DEFAULT_FIDELITY_THRESHOLD,
    ) -> None:
        """
        Create a pipeline from its components.

        Args:
            parser: Transcribes figures into OpenQASM 3.
            generator: Translates transcriptions into verified-faithful Qiskit
                        code.
            verifier: Builds the verification checks for each figure.
            repair_agent: Corrects transcriptions that fail verification.
            max_repair_iterations: Repair attempts allowed per figure.
            usage_tracker: The tracker shared by this pipeline's models.
            fidelity_threshold: Fidelity at which a repaired circuit counts as
                unchanged from the one it replaced.

        Returns:
            None.
        """
        self._parser = parser
        self._generator = generator
        self._verifier = verifier
        self._repair_agent = repair_agent
        self._max_repair_iterations = max_repair_iterations
        self._usage_tracker = usage_tracker
        self._fidelity_threshold = fidelity_threshold

    def run(self, circuit_input: CircuitInput) -> PipelineResult:
        """
        Convert one figure into code with a trust label.

        Any failure yields a FLAGGED result with an error message instead of an
        exception, so system doesn't silently returns code it couldn't confirm.

        Args:
            circuit_input: The figure and its accompanying text.

        Returns:
            PipelineResult: The final code, verification report, repair
                            history and usage.
        """
        usage_mark = self._usage_tracker.mark()
        started_at = time.perf_counter()
        candidate: _Candidate | None = None
        repair_steps: list[RepairStep] = []
        error_message: str | None = None
        abstained = False
        try:
            suite = self._verifier.create_suite(circuit_input)
            candidate = self._build_candidate(
                self._parser.parse(circuit_input),
                suite
            )
            for iteration in range(1, self._max_repair_iterations + 1):
                if candidate.report.label is TrustLabel.VERIFIED:
                    break
                repaired_parse = self._repair_agent.repair(
                    circuit_input,
                    candidate.parsed,
                    candidate.report
                )
                if self._is_unchanged(candidate.parsed, repaired_parse):
                    # Re-verifying the same circuit would only repeat the
                    # same report, so stop instead of paying for it again.
                    logger.info(
                        "Repair %d returned an equivalent circuit; stopping.",
                        iteration,
                    )
                    repair_steps.append(RepairStep(
                        iteration=iteration,
                        addressed_discrepancies=(
                            candidate.report.discrepancies
                        ),
                        revised_qasm=repaired_parse.qasm,
                        label_after_repair=candidate.report.label,
                        changed_circuit=False,
                    ))
                    break
                repaired = self._build_candidate(repaired_parse, suite)
                repair_steps.append(RepairStep(
                    iteration=iteration,
                    addressed_discrepancies=candidate.report.discrepancies,
                    revised_qasm=repaired.parsed.qasm,
                    label_after_repair=repaired.report.label,
                ))
                candidate = repaired
            if (
                candidate.report.label is TrustLabel.VERIFIED
                and any(step.changed_circuit for step in repair_steps)
            ):
                # Repair was steered by these same checks, so confirm the
                # repaired circuit against a reading made after it.
                candidate = replace(candidate, report=suite.confirm(
                    candidate.generated, candidate.report
                ))
        except QuScribeError as error:
            logger.warning("Pipeline stopped early: %s", error)
            error_message = str(error)
            abstained = isinstance(error, UnderspecifiedCircuitError)

        completed_cleanly = candidate is not None and error_message is None

        return PipelineResult(
            label=(
                candidate.report.label
                if completed_cleanly else TrustLabel.FLAGGED
            ),
            parsed=candidate.parsed if candidate else None,
            generated=candidate.generated if candidate else None,
            report=candidate.report if candidate else None,
            repair_steps=tuple(repair_steps),
            usage=self._usage_tracker.summarize(usage_mark),
            wall_clock_seconds=time.perf_counter() - started_at,
            error_message=error_message,
            abstained=abstained
        )

    def _is_unchanged(
        self,
        previous: ParsedCircuit,
        revised: ParsedCircuit,
    ) -> bool:
        """
        Tell whether a repair returned an equivalent circuit.

        Args:
            previous: The transcription the repair was asked to fix.
            revised: The repair agent's transcription.

        Returns:
            bool: True when both have the same qubits, the same unitary (up
                to the fidelity threshold) and the same measurements.
        """
        if previous.circuit.num_qubits != revised.circuit.num_qubits:
            return False
        try:
            return compare_circuits(
                revised.circuit,
                previous.circuit,
                self._fidelity_threshold,
                compare_measurements=True,
            ).is_equivalent
        except CircuitAnalysisError:
            return False

    def _build_candidate(
        self,
        parsed: ParsedCircuit,
        suite: VerificationSuite
    ) -> _Candidate:
        """
        Generate code for a transcription and verify it.

        Args:
            parsed: The transcription.
            suite: The verification checks for the current figure.

        Returns:
            _Candidate: The transcription, its code, and the verification
                        report.

        Raises:
            GenerationFailedError: If no faithful code can be generated.
        """
        generated = self._generator.generate(parsed)
        return _Candidate(
            parsed=parsed,
            generated=generated,
            report=suite.verify(generated)
        )

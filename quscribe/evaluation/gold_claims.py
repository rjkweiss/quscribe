"""
Hand-checked claims stored in benchmark metadata, converted into the same
claim entries the claim extractor produces.

The benchmark metadata records each paper's claims in several fields
(expected_outcome, test_instances, unitary_target, ...). Turning them into
claim entries lets the verifier test them exactly as it tests extracted
claims, which gives the gold-claims ablation: how well does the verifier do
when claim extraction is perfect?
"""

import math
import re
from collections.abc import Mapping
from typing import Any

# c[i] = measure q[j];   (also accepts "measure q[j] -> c[i];")
MEASURE_ASSIGNMENT = re.compile(r"c\[(\d+)\]\s*=\s*measure\s+q\[(\d+)\]")
MEASURE_ARROW = re.compile(r"measure\s+q\[(\d+)\]\s*->\s*c\[(\d+)\]")
QUBIT_REFERENCE = re.compile(r"q\[(\d+)\]")
QUBIT_RANGE = re.compile(r"q\[(\d+)\.\.(\d+)\]")
DICKE_STATE = re.compile(r"D\^?\(?(\d+)\)?_?\(?(\d+)\)?")


def measured_qubits(reference_qasm: str) -> list[int] | None:
    """
    List the measured qubits in classical-bit order (c[0] first).

    Bitstrings in the metadata are written c[0] first, so a claim over
    measured bits needs to know which qubit each bit came from. Only the
    measurement map is read from the reference, never its gates.

    Args:
        reference_qasm: The reference program.

    Returns:
        list[int] | None: Qubit for each classical bit, or None when nothing
            is measured (then bitstrings cover every qubit).
    """
    pairs = {
        int(bit): int(qubit)
        for bit, qubit in MEASURE_ASSIGNMENT.findall(reference_qasm)
    }
    pairs.update(
        {
            int(bit): int(qubit)
            for qubit, bit in MEASURE_ARROW.findall(reference_qasm)
        }
    )
    return [pairs[bit] for bit in sorted(pairs)] or None


def dicke_amplitudes(qubit_count: int, excitations: int) -> dict[str, list]:
    """
    Amplitudes of the Dicke state |D^n_k>: all n-bit strings with k ones,
    equally weighted.

    Args:
        qubit_count: n.
        excitations: k.

    Returns:
        dict[str, list]: Bitstring -> [real, imaginary].
    """
    strings = [
        format(index, f"0{qubit_count}b")
        for index in range(2**qubit_count)
        if format(index, f"0{qubit_count}b").count("1") == excitations
    ]
    amplitude = 1 / math.sqrt(len(strings))
    return {bitstring: [amplitude, 0.0] for bitstring in strings}


def gold_claim_payloads(
    metadata: Mapping[str, Any],
    reference_qasm: str,
) -> list[dict[str, Any]]:
    """
    Convert a figure's metadata claims into claim entries.

    Args:
        metadata: The figure's metadata JSON.
        reference_qasm: Its reference program (only its measurement map is
            used).

    Returns:
        list[dict[str, Any]]: Claim entries in the extractor's JSON format.
    """
    description = (
        metadata.get("claims_source_text")
        or metadata.get("caption")
        or metadata.get("figure_id", "metadata claim")
    )
    # Claims are about the measured qubits; "claim_qubits" names them when
    # the figure draws no measurements.
    qubits = metadata.get("claim_qubits") or measured_qubits(reference_qasm)
    payloads: list[dict[str, Any]] = []

    def with_qubits(entry: dict[str, Any]) -> dict[str, Any]:
        if qubits is not None:
            entry["qubits"] = qubits
        return entry

    if metadata.get("expected_outcome"):
        payloads.append(
            with_qubits(
                {
                    "kind": "probability_distribution",
                    "description": description,
                    "probabilities": metadata["expected_outcome"],
                }
            )
        )

    for outcome, probability in (
        metadata.get("claimed_outcome_probabilities") or {}
    ).items():
        payloads.append(
            with_qubits(
                {
                    "kind": "outcome_probability",
                    "description": description,
                    "outcome": outcome,
                    "probability": probability,
                }
            )
        )

    for instance in metadata.get("test_instances") or []:
        entry = with_qubits(
            {
                "kind": "probability_distribution",
                "description": (
                    f"{description} [test {instance.get('name', '')}]"
                ),
                "probabilities": instance["expected"],
            }
        )
        if instance.get("prep", "").strip():
            entry["input_prep_qasm"] = instance["prep"]
        payloads.append(entry)

    ancilla_zero = [
        int(qubit)
        for qubit in QUBIT_REFERENCE.findall(
            metadata.get("claimed_equivalence_condition") or ""
        )
    ]
    if metadata.get("unitary_target"):
        payloads.append(
            {
                "kind": "implements_gate",
                "description": description,
                "gate": metadata["unitary_target"],
                "ancilla_zero": ancilla_zero,
            }
        )
    if metadata.get("claimed_equivalent_qasm"):
        payloads.append(
            {
                "kind": "equivalent_circuit",
                "description": description,
                "qasm": metadata["claimed_equivalent_qasm"],
                "ancilla_zero": ancilla_zero,
            }
        )

    post_selection = metadata.get("post_selection_claim")
    if post_selection:
        payloads.append(
            _post_selection_payload(post_selection, metadata, description)
        )
    return payloads


def _post_selection_payload(
    claim: Mapping[str, Any],
    metadata: Mapping[str, Any],
    description: str,
) -> dict[str, Any]:
    """
    Convert a post_selection_claim such as
    ``{"measure": "q[5]", "outcome": "0", "state_on": "q[0..4]",
    "state": "|D^(3)_5>"}``.

    The input state comes from ``claim["prep"]`` or, failing that, the first
    test instance, since the claim is about that input.

    Args:
        claim: The metadata post-selection claim.
        metadata: The whole metadata, for the input preparation.
        description: Description for the claim entry.

    Returns:
        dict[str, Any]: A post_selected_state claim entry.

    Raises:
        ValueError: If the state is not a Dicke state written as D^(k)_n and
            no ``amplitudes`` are given.
    """
    measured = [
        int(qubit) for qubit in QUBIT_REFERENCE.findall(claim["measure"])
    ]
    if "amplitudes" in claim:
        amplitudes = claim["amplitudes"]
    else:
        match = DICKE_STATE.search(claim.get("state", ""))
        if match is None:
            raise ValueError(
                f"Cannot read the post-selected state {claim.get('state')!r}; "
                'give "amplitudes" in the metadata.'
            )
        excitations, qubit_count = int(match.group(1)), int(match.group(2))
        amplitudes = dicke_amplitudes(qubit_count, excitations)
    entry: dict[str, Any] = {
        "kind": "post_selected_state",
        "description": description,
        "measured_qubits": measured,
        "outcome": claim["outcome"],
        "amplitudes": amplitudes,
    }
    if "probability" in claim:
        entry["probability"] = claim["probability"]
    prep = claim.get("prep") or next(
        (
            instance.get("prep")
            for instance in metadata.get("test_instances") or []
        ),
        None,
    )
    if prep:
        entry["input_prep_qasm"] = prep
    return entry

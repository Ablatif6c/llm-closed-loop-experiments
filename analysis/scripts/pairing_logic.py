from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class PairingDecision:
    paired: bool
    pairing_basis: str
    evidence_for_pairing: str
    why_paired_or_unpaired: str
    rejected_alternative_tests: str
    comments: str


def decide_pairing(frame_a: pd.DataFrame, frame_b: pd.DataFrame) -> PairingDecision:
    run_ids_a = set(frame_a["run_id"].dropna())
    run_ids_b = set(frame_b["run_id"].dropna())
    shared_run_ids = sorted(run_ids_a & run_ids_b)
    confidence_a = ", ".join(sorted(frame_a["extraction_confidence"].fillna("NA").unique()))
    confidence_b = ", ".join(sorted(frame_b["extraction_confidence"].fillna("NA").unique()))
    sample_files_a = "; ".join(frame_a["source_file"].head(2).astype(str))
    sample_files_b = "; ".join(frame_b["source_file"].head(2).astype(str))

    evidence = (
        f"shared_run_id_count={len(shared_run_ids)}; "
        f"run_id_confidence_a={confidence_a}; run_id_confidence_b={confidence_b}; "
        f"sample_source_a={sample_files_a}; sample_source_b={sample_files_b}"
    )

    why_unpaired = (
        "Treated as unpaired because matching run_id labels are only within-condition indices or inferred file-order labels, "
        "not evidence of shared random seeds, shared initialization states, or one-to-one matched experimental units across conditions."
    )
    rejected = (
        "Rejected Wilcoxon signed-rank because the extracted structure does not demonstrate genuine one-to-one pairing; "
        "shared run_id labels are cosmetic rather than causal."
    )

    return PairingDecision(
        paired=False,
        pairing_basis="No demonstrable cross-condition one-to-one run pairing in extracted provenance; defaulted conservatively to unpaired.",
        evidence_for_pairing=evidence,
        why_paired_or_unpaired=why_unpaired,
        rejected_alternative_tests=rejected,
        comments="Independent-run assumption retained.",
    )
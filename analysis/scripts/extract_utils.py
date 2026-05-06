from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import pandas as pd


PHOTOCAT_MAX = 28.37
PETANQUE_MAX = 100.0
TOLERANCE = 0.15


@dataclass(frozen=True)
class ConditionSpec:
    section: str
    problem: str
    figure_or_table: str
    condition: str
    model: str
    method: str
    batch_size: int
    initialization_size: int
    prompt_condition: str
    reasoning_level: str
    metric_name: str
    max_value_reference: float
    source_glob: str
    expected_n_runs: int = 20
    condition_note: str = ""


CONDITION_SPECS: list[ConditionSpec] = [
    ConditionSpec(
        section="3.1.1",
        problem="photocatalysis_10D",
        figure_or_table="Table 1 / Fig. 1; Table 3 / Fig. 4; Table 6 / Fig. 10",
        condition="bo_only",
        model="none",
        method="BO",
        batch_size=10,
        initialization_size=50,
        prompt_condition="none",
        reasoning_level="none",
        metric_name="HER",
        max_value_reference=PHOTOCAT_MAX,
        source_glob="section_3.1.1/csv_files_BO-LLM-hybrids_photocat_3.1.1/BO-only/*.csv",
        condition_note="BO-only baseline reused across Tables 1, 3, and 6; reasoning-log completeness is N/A.",
    ),
    ConditionSpec(
        section="3.1.1",
        problem="photocatalysis_10D",
        figure_or_table="Table 1 / Fig. 1; Table 3 / Fig. 4",
        condition="o4_mini_bo_hybrid",
        model="o4-mini",
        method="hybrid",
        batch_size=10,
        initialization_size=50,
        prompt_condition="none",
        reasoning_level="medium",
        metric_name="HER",
        max_value_reference=PHOTOCAT_MAX,
        source_glob="section_3.1.1/csv_files_BO-LLM-hybrids_photocat_3.1.1/BO-o4-mini-med-csv/*.csv",
    ),
    ConditionSpec(
        section="3.1.1",
        problem="photocatalysis_10D",
        figure_or_table="Table 1 / Fig. 1",
        condition="gemini_2_5_flash_bo_hybrid",
        model="gemini-2.5-flash",
        method="hybrid",
        batch_size=10,
        initialization_size=50,
        prompt_condition="none",
        reasoning_level="medium",
        metric_name="HER",
        max_value_reference=PHOTOCAT_MAX,
        source_glob="section_3.1.1/csv_files_BO-LLM-hybrids_photocat_3.1.1/BO_gem_flash_med-csv/*.csv",
    ),
    ConditionSpec(
        section="3.1.1",
        problem="photocatalysis_10D",
        figure_or_table="Table 1 / Fig. 1; Table 3 / Fig. 4",
        condition="gpt_5_mini_bo_hybrid",
        model="gpt-5-mini",
        method="hybrid",
        batch_size=10,
        initialization_size=50,
        prompt_condition="none",
        reasoning_level="medium",
        metric_name="HER",
        max_value_reference=PHOTOCAT_MAX,
        source_glob="section_3.1.1/csv_files_BO-LLM-hybrids_photocat_3.1.1/BO-gpt-5-mini-med-csv/*.csv",
    ),
    ConditionSpec(
        section="3.1.1",
        problem="photocatalysis_10D",
        figure_or_table="Table 1 / Fig. 1; Table 3 / Fig. 4",
        condition="gpt_5_bo_hybrid",
        model="gpt-5",
        method="hybrid",
        batch_size=10,
        initialization_size=50,
        prompt_condition="none",
        reasoning_level="medium",
        metric_name="HER",
        max_value_reference=PHOTOCAT_MAX,
        source_glob="section_3.1.1/csv_files_BO-LLM-hybrids_photocat_3.1.1/BO-gpt-5-med-csv/*.csv",
    ),
    ConditionSpec(
        section="3.1.1",
        problem="photocatalysis_10D",
        figure_or_table="Table 1 / Fig. 1; Table 3 / Fig. 4; Table 6 / Fig. 10",
        condition="o3_bo_hybrid",
        model="o3",
        method="hybrid",
        batch_size=10,
        initialization_size=50,
        prompt_condition="none",
        reasoning_level="medium",
        metric_name="HER",
        max_value_reference=PHOTOCAT_MAX,
        source_glob="section_3.1.1/csv_files_BO-LLM-hybrids_photocat_3.1.1/BO_o3_med-csv/*.csv",
        condition_note="Used as the no-prompt baseline in Table 6.",
    ),
    ConditionSpec(
        section="3.1.2",
        problem="petanque_7D",
        figure_or_table="Table 3 / Fig. 4",
        condition="bo_only",
        model="none",
        method="BO",
        batch_size=10,
        initialization_size=50,
        prompt_condition="none",
        reasoning_level="none",
        metric_name="score",
        max_value_reference=PETANQUE_MAX,
        source_glob="section_3.1.2/csv_files_BO-LLM-hybrids_petanque_3.1.2/CSV files (Vanilla BO)/*.csv",
        condition_note="Vanilla BO baseline; reasoning-log completeness is N/A.",
    ),
    ConditionSpec(
        section="3.1.2",
        problem="petanque_7D",
        figure_or_table="Table 3 / Fig. 4",
        condition="o3_bo_hybrid",
        model="o3",
        method="hybrid",
        batch_size=10,
        initialization_size=50,
        prompt_condition="none",
        reasoning_level="medium",
        metric_name="score",
        max_value_reference=PETANQUE_MAX,
        source_glob="section_3.1.2/csv_files_BO-LLM-hybrids_petanque_3.1.2/CSV files (o3 med)/*.csv",
    ),
    ConditionSpec(
        section="3.2",
        problem="photocatalysis_10D",
        figure_or_table="Table 3 / Fig. 4",
        condition="gpt_5_only",
        model="gpt-5",
        method="LLM-only",
        batch_size=10,
        initialization_size=50,
        prompt_condition="none",
        reasoning_level="medium",
        metric_name="HER",
        max_value_reference=PHOTOCAT_MAX,
        source_glob="section_3.2/Effect of model_batch_10/csv_files_LLM-only_photocat/gpt-5_med_batch_10_csv/*.csv",
        condition_note="Run IDs are inferred from sorted filenames because CSV filenames are timestamp-based.",
    ),
    ConditionSpec(
        section="3.2",
        problem="photocatalysis_10D",
        figure_or_table="Table 3 / Fig. 4",
        condition="gpt_5_mini_only",
        model="gpt-5-mini",
        method="LLM-only",
        batch_size=10,
        initialization_size=50,
        prompt_condition="none",
        reasoning_level="medium",
        metric_name="HER",
        max_value_reference=PHOTOCAT_MAX,
        source_glob="section_3.2/Effect of model_batch_10/csv_files_LLM-only_photocat/gpt-5-mini_med_batch_10_csv/*.csv",
    ),
    ConditionSpec(
        section="3.2",
        problem="photocatalysis_10D",
        figure_or_table="Table 3 / Fig. 4",
        condition="o3_only",
        model="o3",
        method="LLM-only",
        batch_size=10,
        initialization_size=50,
        prompt_condition="none",
        reasoning_level="medium",
        metric_name="HER",
        max_value_reference=PHOTOCAT_MAX,
        source_glob="section_3.2/Effect of model_batch_10/csv_files_LLM-only_photocat/o3_med_batch_10_csv/*.csv",
    ),
    ConditionSpec(
        section="3.2",
        problem="photocatalysis_10D",
        figure_or_table="Table 3 / Fig. 4",
        condition="o4_mini_only",
        model="o4-mini",
        method="LLM-only",
        batch_size=10,
        initialization_size=50,
        prompt_condition="none",
        reasoning_level="medium",
        metric_name="HER",
        max_value_reference=PHOTOCAT_MAX,
        source_glob="section_3.2/Effect of model_batch_10/csv_files_LLM-only_photocat/o4-mini_med_batch_10_csv/*.csv",
    ),
    ConditionSpec(
        section="3.2",
        problem="petanque_7D",
        figure_or_table="Table 3 / Fig. 4",
        condition="o3_only",
        model="o3",
        method="LLM-only",
        batch_size=10,
        initialization_size=50,
        prompt_condition="none",
        reasoning_level="medium",
        metric_name="score",
        max_value_reference=PETANQUE_MAX,
        source_glob="section_3.2/Effect of model_batch_10/csv_files_LLM-only_petanque_o3/*.csv",
        condition_note="No matching pétanque log folder was found under section_3.2.",
    ),
    ConditionSpec(
        section="3.3.1",
        problem="photocatalysis_10D",
        figure_or_table="Table 6 / Fig. 10",
        condition="prompt_bad_o3_bo",
        model="o3",
        method="hybrid",
        batch_size=10,
        initialization_size=50,
        prompt_condition="bad",
        reasoning_level="medium",
        metric_name="HER",
        max_value_reference=PHOTOCAT_MAX,
        source_glob="section_3.3.1/csv_files_3_3_1/Team ideas 1/*.csv",
        condition_note="Prompt condition mapped from Team ideas 1.",
    ),
    ConditionSpec(
        section="3.3.1",
        problem="photocatalysis_10D",
        figure_or_table="Table 6 / Fig. 10",
        condition="prompt_mixed_o3_bo",
        model="o3",
        method="hybrid",
        batch_size=10,
        initialization_size=50,
        prompt_condition="mixed",
        reasoning_level="medium",
        metric_name="HER",
        max_value_reference=PHOTOCAT_MAX,
        source_glob="section_3.3.1/csv_files_3_3_1/Team ideas 2/*.csv",
        condition_note="Prompt condition mapped from Team ideas 2.",
    ),
    ConditionSpec(
        section="3.3.1",
        problem="photocatalysis_10D",
        figure_or_table="Table 6 / Fig. 10",
        condition="prompt_good_o3_bo",
        model="o3",
        method="hybrid",
        batch_size=10,
        initialization_size=50,
        prompt_condition="good",
        reasoning_level="medium",
        metric_name="HER",
        max_value_reference=PHOTOCAT_MAX,
        source_glob="section_3.3.1/csv_files_3_3_1/Team ideas 3/*.csv",
        condition_note="Prompt condition mapped from Team ideas 3.",
    ),
    ConditionSpec(
        section="3.4",
        problem="photocatalysis_10D",
        figure_or_table="Table 9 / Fig. 13",
        condition="bo_only",
        model="none",
        method="BO",
        batch_size=1,
        initialization_size=30,
        prompt_condition="none",
        reasoning_level="none",
        metric_name="HER",
        max_value_reference=PHOTOCAT_MAX,
        source_glob="section_3.4/BO_only_batch=1_3.4/BO_only_csv_files_3.4/*.csv",
        condition_note="Batch-1 BO-only baseline; reasoning-log completeness is N/A.",
    ),
    ConditionSpec(
        section="3.4",
        problem="photocatalysis_10D",
        figure_or_table="Table 9 / Fig. 13",
        condition="saas_bo_only",
        model="none",
        method="BO",
        batch_size=1,
        initialization_size=30,
        prompt_condition="none",
        reasoning_level="none",
        metric_name="HER",
        max_value_reference=PHOTOCAT_MAX,
        source_glob="section_3.4/SAAS_BO_only_batch=1_3.4/SAAS BO_only_csv_files_3.4/*.csv",
        condition_note="Batch-1 SAAS BO-only baseline; reasoning-log completeness is N/A.",
    ),
    ConditionSpec(
        section="3.4",
        problem="photocatalysis_10D",
        figure_or_table="Table 9 / Fig. 13",
        condition="o3_bo_hybrid",
        model="o3",
        method="hybrid",
        batch_size=1,
        initialization_size=30,
        prompt_condition="none",
        reasoning_level="medium",
        metric_name="HER",
        max_value_reference=PHOTOCAT_MAX,
        source_glob="section_3.4/BORA_o3_BO_batch=1_3.4/BORA_o3_BO_batch=1_csv_files_3.4/*.csv",
        condition_note="Batch-1 hybrid condition; run IDs are inferred from sorted filenames.",
    ),
    ConditionSpec(
        section="3.4",
        problem="photocatalysis_10D",
        figure_or_table="Table 9 / Fig. 13",
        condition="o3_saas_bo_hybrid",
        model="o3",
        method="hybrid",
        batch_size=1,
        initialization_size=30,
        prompt_condition="none",
        reasoning_level="medium",
        metric_name="HER",
        max_value_reference=PHOTOCAT_MAX,
        source_glob="section_3.4/BORA_o3_SAAS_BO_batch=1_3.4/BORA_o3_SAAS_BO_batch=1_csv_files_3.4/*.csv",
        condition_note="Batch-1 SAAS hybrid condition; run IDs are inferred from sorted filenames.",
    ),
    ConditionSpec(
        section="3.4",
        problem="photocatalysis_10D",
        figure_or_table="Table 9 / Fig. 13",
        condition="o3_only",
        model="o3",
        method="LLM-only",
        batch_size=1,
        initialization_size=30,
        prompt_condition="none",
        reasoning_level="medium",
        metric_name="HER",
        max_value_reference=PHOTOCAT_MAX,
        source_glob="section_3.4/o3-only_batch=1_3.4/o3-only_batch=1_csv_files_3.4/*.csv",
        condition_note="Batch-1 LLM-only condition; per-run reasoning logs are not fully deposited.",
    ),
]


# Paper-reported average metric at experiment 25, keyed by (section, problem, condition).
# Sources: Table 1 (3.1.1), Table 2 (3.1.2), Table 5 batch-10 row (3.2 o3_only),
#          Table 6 (3.3.1), Table 9 (3.4).
REPORTED_AT_25_METRICS: dict[tuple[str, str, str], float] = {
    # Table 1 -- Section 3.1.1 hybrid LLM/BO, batch=10, photocatalysis
    ("3.1.1", "photocatalysis_10D", "bo_only"): 0.6,
    ("3.1.1", "photocatalysis_10D", "o4_mini_bo_hybrid"): 7.5,
    ("3.1.1", "photocatalysis_10D", "gemini_2_5_flash_bo_hybrid"): 11.3,
    ("3.1.1", "photocatalysis_10D", "gpt_5_mini_bo_hybrid"): 12.5,
    ("3.1.1", "photocatalysis_10D", "gpt_5_bo_hybrid"): 7.5,
    ("3.1.1", "photocatalysis_10D", "o3_bo_hybrid"): 10.5,
    # Table 2 -- Section 3.1.2 hybrid LLM/BO, batch=10, petanque
    ("3.1.2", "petanque_7D", "bo_only"): 9.3,
    ("3.1.2", "petanque_7D", "o3_bo_hybrid"): 59.9,
    # Table 5 (batch=10 row) -- Section 3.2, o3-only photocatalysis
    ("3.2", "photocatalysis_10D", "o3_only"): 11.0,
    # Table 6 -- Section 3.3.1 human-hypothesis prompts
    ("3.3.1", "photocatalysis_10D", "prompt_bad_o3_bo"): 2.0,
    ("3.3.1", "photocatalysis_10D", "prompt_mixed_o3_bo"): 5.0,
    ("3.3.1", "photocatalysis_10D", "prompt_good_o3_bo"): 18.0,
    # Table 9 -- Section 3.4, batch=1
    ("3.4", "photocatalysis_10D", "bo_only"): 1.1,
    ("3.4", "photocatalysis_10D", "saas_bo_only"): 0.4,
    ("3.4", "photocatalysis_10D", "o3_bo_hybrid"): 10.4,
    ("3.4", "photocatalysis_10D", "o3_saas_bo_hybrid"): 10.4,
    ("3.4", "photocatalysis_10D", "o3_only"): 10.3,
}

# Paper-reported average metric at experiment 150, keyed by (section, problem, condition).
# Section is required because the same condition name (e.g. bo_only, o3_bo_hybrid) appears
# in multiple sections with different batch sizes and therefore different reported values.
REPORTED_FINAL_METRICS: dict[tuple[str, str, str], float] = {
    # Table 1 -- Section 3.1.1 hybrid LLM/BO, batch=10, photocatalysis
    ("3.1.1", "photocatalysis_10D", "bo_only"): 11.6,
    ("3.1.1", "photocatalysis_10D", "o4_mini_bo_hybrid"): 20.2,
    ("3.1.1", "photocatalysis_10D", "gemini_2_5_flash_bo_hybrid"): 20.7,
    ("3.1.1", "photocatalysis_10D", "gpt_5_mini_bo_hybrid"): 21.5,
    ("3.1.1", "photocatalysis_10D", "gpt_5_bo_hybrid"): 25.1,
    ("3.1.1", "photocatalysis_10D", "o3_bo_hybrid"): 25.3,
    # Table 2 -- Section 3.1.2 hybrid LLM/BO, batch=10, petanque
    ("3.1.2", "petanque_7D", "bo_only"): 52.6,
    ("3.1.2", "petanque_7D", "o4_mini_bo_hybrid"): 94.1,
    ("3.1.2", "petanque_7D", "o3_bo_hybrid"): 98.2,
    ("3.1.2", "petanque_7D", "gpt_5_bo_hybrid"): 99.2,
    # Table 3 -- Section 3.2 LLM-only, batch=10, photocatalysis
    ("3.2", "photocatalysis_10D", "o4_mini_only"): 19.6,
    ("3.2", "photocatalysis_10D", "gpt_5_mini_only"): 21.2,
    ("3.2", "photocatalysis_10D", "gpt_5_only"): 21.3,
    ("3.2", "photocatalysis_10D", "o3_only"): 26.2,
    # Table 3 -- Section 3.2 LLM-only, batch=10, petanque
    ("3.2", "petanque_7D", "o3_only"): 99.5,
    # Table 6 -- Section 3.3.1 human-hypothesis prompts
    ("3.3.1", "photocatalysis_10D", "prompt_bad_o3_bo"): 20.8,
    ("3.3.1", "photocatalysis_10D", "prompt_mixed_o3_bo"): 21.6,
    ("3.3.1", "photocatalysis_10D", "prompt_good_o3_bo"): 25.8,
    # Table 9 -- Section 3.4, batch=1 (different from Table 1 batch=10 values)
    ("3.4", "photocatalysis_10D", "bo_only"): 19.1,
    ("3.4", "photocatalysis_10D", "saas_bo_only"): 9.8,
    ("3.4", "photocatalysis_10D", "o3_bo_hybrid"): 24.9,
    ("3.4", "photocatalysis_10D", "o3_saas_bo_hybrid"): 24.0,
    ("3.4", "photocatalysis_10D", "o3_only"): 27.0,
}


RUN_ID_RE = re.compile(r"(?:^|[_\s-])Run[_\s]?([0-9]+)", re.IGNORECASE)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def relative_posix(path: Path) -> str:
    return path.relative_to(repo_root()).as_posix()


def windows_safe_path(path: Path) -> str:
    resolved = str(path.resolve())
    if resolved.startswith("\\\\?\\"):
        return resolved
    if re.match(r"^[A-Za-z]:\\", resolved):
        return "\\\\?\\" + resolved
    return resolved


def file_sort_key(path: Path) -> tuple[str, str]:
    return (path.name.lower(), relative_posix(path))


def discover_files(spec: ConditionSpec) -> list[Path]:
    return sorted(repo_root().glob(spec.source_glob), key=file_sort_key)


def normalize_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    for column in df.columns:
        if column == "Hypothesis":
            continue
        converted = pd.to_numeric(df[column], errors="coerce")
        if not converted.isna().all():
            df[column] = converted.where(converted.notna(), df[column])
    return df


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "Batch Number": "batch_number",
        "Sample Number": "sample_number",
        "Hydrogen Evolution Rate": "observed_value",
        "Score": "observed_value",
        "Sodium disilicate": "Sodium_disilicate",
    }
    df = df.rename(columns=rename_map)
    return df


def parse_run_id(path: Path, ordinal: int) -> tuple[str, str, str]:
    match = RUN_ID_RE.search(path.stem)
    if match:
        run_id = f"run_{int(match.group(1)):02d}"
        return run_id, "high", "run_id read directly from filename"
    run_id = f"run_{ordinal:02d}"
    return run_id, "medium", "run_id inferred from sorted filename order"


def infer_point_origin(method: str, hypothesis: object) -> str:
    if method == "BO":
        return "BO"
    if method == "LLM-only":
        return "LLM"
    if pd.isna(hypothesis):
        return "unknown"
    label = str(hypothesis).strip().upper()
    if label == "VANILLA_BO":
        return "BO"
    return "LLM"


def extract_one_run(spec: ConditionSpec, path: Path, ordinal: int) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]], list[str]]:
    warnings: list[str] = []
    run_id, confidence, run_note = parse_run_id(path, ordinal)
    try:
        df = pd.read_csv(windows_safe_path(path))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Unable to read source CSV: {relative_posix(path)}") from exc
    df = normalize_numeric_frame(df)
    df = standardize_columns(df)

    if "sample_number" not in df.columns:
        df["sample_number"] = range(1, len(df) + 1)
        warnings.append(f"{relative_posix(path)}: sample number missing; generated from row order")

    df = df.sort_values(["sample_number"], kind="stable").reset_index(drop=True)
    df["experiment_number"] = pd.to_numeric(df["sample_number"], errors="coerce")
    if df["experiment_number"].isna().any():
        df["experiment_number"] = range(1, len(df) + 1)
        warnings.append(f"{relative_posix(path)}: non-numeric sample numbers; replaced with row order")

    if "batch_number" not in df.columns:
        df["batch_number"] = pd.NA
        warnings.append(f"{relative_posix(path)}: batch number missing")

    if "observed_value" not in df.columns:
        raise ValueError(f"No observed metric column found in {relative_posix(path)}")

    df["best_so_far"] = pd.to_numeric(df["observed_value"], errors="coerce").cummax()
    prior_best = df["best_so_far"].shift(1)
    df["is_incumbent_best"] = prior_best.isna() | (df["observed_value"] >= prior_best)
    if "Hypothesis" in df.columns:
        df["point_origin"] = df["Hypothesis"].map(lambda value: infer_point_origin(spec.method, value))
    else:
        df["Hypothesis"] = pd.NA
        df["point_origin"] = spec.method.replace("LLM-only", "LLM") if spec.method != "BO" else "BO"

    metric_at_25 = df.loc[df["experiment_number"] == 25, "best_so_far"]
    metric_at_150 = df.loc[df["experiment_number"] == 150, "best_so_far"]
    final_metric = df["best_so_far"].iloc[-1] if not df.empty else pd.NA

    notes = [spec.condition_note, run_note]
    note_text = "; ".join(part for part in notes if part)
    summary_row = {
        "section": spec.section,
        "problem": spec.problem,
        "figure_or_table": spec.figure_or_table,
        "condition": spec.condition,
        "model": spec.model,
        "method": spec.method,
        "batch_size": spec.batch_size,
        "initialization_size": spec.initialization_size,
        "run_id": run_id,
        "prompt_condition": spec.prompt_condition,
        "reasoning_level": spec.reasoning_level,
        "metric_name": spec.metric_name,
        "metric_at_25": metric_at_25.iloc[0] if not metric_at_25.empty else pd.NA,
        "metric_at_150": metric_at_150.iloc[0] if not metric_at_150.empty else pd.NA,
        "final_metric": final_metric,
        "reached_max": bool(pd.notna(final_metric) and final_metric >= spec.max_value_reference),
        "max_value_reference": spec.max_value_reference,
        "source_file": relative_posix(path),
        "source_type": "csv",
        "extraction_confidence": confidence,
        "notes": note_text or pd.NA,
    }

    chemistry_columns = [
        "AcidRed871",
        "LCysteine",
        "MethyleneBlue",
        "NaCl",
        "NaOH",
        "P10",
        "PVP",
        "RhodamineB1",
        "SDS",
        "Sodium_disilicate",
    ]
    petanque_columns = ["h0", "v0", "mass", "yaw_deg", "spin_rpm", "pitch_deg", "spin_axis_deg"]

    for column in chemistry_columns + petanque_columns:
        if column not in df.columns:
            df[column] = pd.NA

    trajectory_rows: list[dict[str, object]] = []
    point_rows: list[dict[str, object]] = []
    for row in df.to_dict(orient="records"):
        row_note_parts = []
        if confidence != "high":
            row_note_parts.append(run_note)
        if spec.method == "hybrid":
            row_note_parts.append("point_origin inferred from Hypothesis marker")
        row_note = "; ".join(dict.fromkeys(part for part in row_note_parts if part))

        trajectory_rows.append(
            {
                "section": spec.section,
                "problem": spec.problem,
                "condition": spec.condition,
                "run_id": run_id,
                "experiment_number": row["experiment_number"],
                "batch_number": row.get("batch_number", pd.NA),
                "best_so_far": row.get("best_so_far", pd.NA),
                "observed_value": row.get("observed_value", pd.NA),
                "point_origin": row.get("point_origin", "unknown"),
                "source_file": relative_posix(path),
                "notes": row_note or pd.NA,
            }
        )
        point_rows.append(
            {
                "section": spec.section,
                "problem": spec.problem,
                "condition": spec.condition,
                "run_id": run_id,
                "batch_number": row.get("batch_number", pd.NA),
                "experiment_number": row["experiment_number"],
                "point_origin": row.get("point_origin", "unknown"),
                "is_incumbent_best": bool(row.get("is_incumbent_best", False)),
                "HER_or_score": row.get("observed_value", pd.NA),
                "AcidRed871": row.get("AcidRed871", pd.NA),
                "LCysteine": row.get("LCysteine", pd.NA),
                "MethyleneBlue": row.get("MethyleneBlue", pd.NA),
                "NaCl": row.get("NaCl", pd.NA),
                "NaOH": row.get("NaOH", pd.NA),
                "P10": row.get("P10", pd.NA),
                "PVP": row.get("PVP", pd.NA),
                "RhodamineB1": row.get("RhodamineB1", pd.NA),
                "SDS": row.get("SDS", pd.NA),
                "Sodium_disilicate": row.get("Sodium_disilicate", pd.NA),
                "h0": row.get("h0", pd.NA),
                "v0": row.get("v0", pd.NA),
                "mass": row.get("mass", pd.NA),
                "yaw_deg": row.get("yaw_deg", pd.NA),
                "spin_rpm": row.get("spin_rpm", pd.NA),
                "pitch_deg": row.get("pitch_deg", pd.NA),
                "spin_axis_deg": row.get("spin_axis_deg", pd.NA),
                "source_file": relative_posix(path),
                "notes": row_note or pd.NA,
            }
        )
    return summary_row, trajectory_rows, point_rows, warnings


def build_all_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    summary_rows: list[dict[str, object]] = []
    trajectory_rows: list[dict[str, object]] = []
    point_rows: list[dict[str, object]] = []
    warnings: list[str] = []

    for spec in CONDITION_SPECS:
        files = discover_files(spec)
        warnings.append(f"{spec.section} {spec.condition}: discovered {len(files)} files")
        if len(files) != spec.expected_n_runs:
            warnings.append(
                f"WARNING: {spec.section} {spec.condition}: expected {spec.expected_n_runs} runs, found {len(files)}"
            )
        for ordinal, path in enumerate(files, start=1):
            summary_row, trajectory_block, point_block, row_warnings = extract_one_run(spec, path, ordinal)
            summary_rows.append(summary_row)
            trajectory_rows.extend(trajectory_block)
            point_rows.extend(point_block)
            warnings.extend(row_warnings)

    summary_df = pd.DataFrame(summary_rows)
    trajectory_df = pd.DataFrame(trajectory_rows)
    point_df = pd.DataFrame(point_rows)

    if not summary_df.empty:
        summary_df = summary_df.sort_values(["section", "problem", "condition", "run_id"], kind="stable")
    if not trajectory_df.empty:
        trajectory_df = trajectory_df.sort_values(
            ["section", "problem", "condition", "run_id", "experiment_number"], kind="stable"
        )
    if not point_df.empty:
        point_df = point_df.sort_values(
            ["section", "problem", "condition", "run_id", "experiment_number"], kind="stable"
        )
    return summary_df, trajectory_df, point_df, warnings


def compute_quality_checks(summary_df: pd.DataFrame, point_df: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    condition_to_spec = {(spec.section, spec.condition, spec.problem): spec for spec in CONDITION_SPECS}

    for (section, problem, condition), group in summary_df.groupby(["section", "problem", "condition"], dropna=False):
        spec = condition_to_spec[(section, condition, problem)]
        unique_runs = group["run_id"].dropna()
        duplicate_run_id_count = int(len(unique_runs) - unique_runs.nunique())
        point_group = point_df[
            (point_df["section"] == section)
            & (point_df["problem"] == problem)
            & (point_df["condition"] == condition)
        ]
        missing_p10_count = int(point_group["P10"].isna().sum()) if not point_group.empty else 0
        reported_150 = REPORTED_FINAL_METRICS.get((section, problem, condition), pd.NA)
        reported_25 = REPORTED_AT_25_METRICS.get((section, problem, condition), pd.NA)
        extracted_150 = group["metric_at_150"].mean() if "metric_at_150" in group else pd.NA
        extracted_25 = group["metric_at_25"].mean() if "metric_at_25" in group else pd.NA
        diff_150 = abs(extracted_150 - reported_150) if pd.notna(reported_150) and pd.notna(extracted_150) else pd.NA
        within_tolerance = bool(diff_150 <= TOLERANCE) if pd.notna(diff_150) else pd.NA

        comments: list[str] = []
        if pd.notna(reported_150):
            comments.append(f"paper_metric_at_150={reported_150}")
            comments.append(f"extracted_metric_at_150_mean={extracted_150:.3f}")
            comments.append(f"metric_at_150_abs_diff={diff_150:.3f}")
            comments.append(f"tolerance={TOLERANCE:.2f}")
            if within_tolerance is False:
                comments.append("metric_at_150 mismatch exceeds tolerance")
                comments.append("repository CSV-derived value retained as source of truth; paper table value flagged for review")
        else:
            comments.append("paper_metric_at_150 unavailable in paper tables")
        if pd.notna(reported_25):
            comments.append(f"paper_metric_at_25={reported_25}")
            if pd.notna(extracted_25):
                diff_25 = abs(extracted_25 - reported_25)
                comments.append(f"extracted_metric_at_25_mean={extracted_25:.3f}")
                comments.append(f"metric_at_25_abs_diff={diff_25:.3f}")
                if diff_25 > TOLERANCE:
                    comments.append("metric_at_25 mismatch exceeds tolerance")
                    comments.append("repository CSV-derived value retained as source of truth; paper table value flagged for review")
        else:
            comments.append("paper_metric_at_25 unavailable in paper tables")
        comments.append("pairwise_comparisons_should_be_treated_as_unpaired")
        if spec.method == "BO":
            comments.append("reasoning-log completeness is N/A for BO-only / SAAS BO-only")
        if problem != "photocatalysis_10D":
            comments.append("missing_P10_count is expected for non-photocatalysis rows")
        if group["extraction_confidence"].eq("medium").any():
            comments.append("at least one run_id was inferred from filename order")

        records.append(
            {
                "condition": condition,
                "section": section,
                "problem": problem,
                "expected_n_runs": spec.expected_n_runs,
                "extracted_n_runs": int(group["run_id"].nunique()),
                "missing_metric_at_150_count": int(group["metric_at_150"].isna().sum()),
                "missing_final_metric_count": int(group["final_metric"].isna().sum()),
                "duplicate_run_id_count": duplicate_run_id_count,
                "missing_P10_count": missing_p10_count,
                "paper_metric_at_25": reported_25,
                "extracted_mean_metric_at_25": extracted_25,
                "paper_metric_at_150": reported_150,
                "extracted_mean_metric_at_150": extracted_150,
                "metric_at_150_abs_diff": diff_150,
                "metric_at_150_within_tolerance": within_tolerance,
                "pairing_assessment": "unpaired",
                "comments": "; ".join(comments),
            }
        )
    quality_df = pd.DataFrame(records)
    if not quality_df.empty:
        quality_df = quality_df.sort_values(["section", "problem", "condition"], kind="stable")
    return quality_df


def write_extraction_log(path: Path, summary_df: pd.DataFrame, trajectory_df: pd.DataFrame, point_df: pd.DataFrame, warnings: Iterable[str]) -> None:
    lines = [
        "Derived data extraction log",
        f"run_level_summary rows: {len(summary_df)}",
        f"run_trajectories_long rows: {len(trajectory_df)}",
        f"proposed_points_long rows: {len(point_df)}",
        "",
        "Messages:",
    ]
    lines.extend(str(item) for item in warnings)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
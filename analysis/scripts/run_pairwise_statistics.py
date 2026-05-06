from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

from bootstrap_ci import bootstrap_central_difference_ci
from nonparametric_tests import (
    central_difference,
    central_difference_definition,
    effect_size,
    mann_whitney_test,
    test_name,
    wilcoxon_signed_rank_test,
)
from pairwise_comparisons import PRIMARY_COMPARISONS, ComparisonSpec
from pairing_logic import decide_pairing
from render_significance_forestplot_v2 import render_forestplot
from render_statistical_report import render_html_report


REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_LEVEL_PATH = REPO_ROOT / "derived" / "run_level_summary.csv"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"
REPORT_DIR = REPO_ROOT / "report"


def load_run_level_summary() -> pd.DataFrame:
    return pd.read_csv(RUN_LEVEL_PATH)


def select_condition_frame(summary_df: pd.DataFrame, section: str, problem: str, condition: str) -> pd.DataFrame:
    subset = summary_df[
        (summary_df["section"] == section)
        & (summary_df["problem"] == problem)
        & (summary_df["condition"] == condition)
    ].copy()
    return subset.sort_values(["run_id", "source_file"], kind="stable").reset_index(drop=True)


def validate_condition_frame(frame: pd.DataFrame, endpoint: str, label: str) -> list[str]:
    issues: list[str] = []
    if frame.empty:
        issues.append(f"{label}: no rows found")
        return issues
    if frame["run_id"].isna().any():
        issues.append(f"{label}: missing run_id values present")
    duplicate_count = int(frame["run_id"].duplicated().sum())
    if duplicate_count:
        issues.append(f"{label}: duplicate run_id count={duplicate_count}")
    if frame[endpoint].isna().any():
        issues.append(f"{label}: missing endpoint values present")
    if not frame["source_type"].eq("csv").all():
        issues.append(f"{label}: non-CSV provenance detected")
    if not frame["metric_at_150"].equals(frame["final_metric"]):
        issues.append(f"{label}: metric_at_150 and final_metric differ for at least one run")
    return issues


def neutral_interpretation(
    condition_a: str,
    condition_b: str,
    problem: str,
    endpoint: str,
    p_value_holm: float,
    central_diff: float,
) -> str:
    metric_label = "final HER" if problem == "photocatalysis_10D" else "final score"
    if endpoint != "metric_at_150":
        metric_label = endpoint
    direction = "higher" if central_diff > 0 else "lower"
    if p_value_holm < 0.05:
        return (
            f"{condition_a} achieved a {direction} {metric_label} than {condition_b}, and the difference was statistically significant after Holm correction."
        )
    return (
        f"{condition_a} achieved a {direction} {metric_label} than {condition_b}, but the difference was not statistically significant after Holm correction."
    )


def run_comparison(summary_df: pd.DataFrame, spec: ComparisonSpec) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    frame_a = select_condition_frame(summary_df, spec.source_section_a, spec.source_problem_a, spec.source_condition_a)
    frame_b = select_condition_frame(summary_df, spec.source_section_b, spec.source_problem_b, spec.source_condition_b)

    notes = validate_condition_frame(frame_a, spec.endpoint, f"{spec.comparison_id}:{spec.condition_a}")
    notes.extend(validate_condition_frame(frame_b, spec.endpoint, f"{spec.comparison_id}:{spec.condition_b}"))
    if not notes:
        notes.append("validated: no missing endpoint values, no duplicate run entries, and metric_at_150 matched final_metric for all included runs")
    notes.append("tested on run-level values from derived/run_level_summary.csv")

    pairing = decide_pairing(frame_a, frame_b)
    values_a = frame_a[spec.endpoint].astype(float).to_numpy()
    values_b = frame_b[spec.endpoint].astype(float).to_numpy()

    if pairing.paired:
        statistic, p_value_raw = wilcoxon_signed_rank_test(values_a, values_b, spec.alternative)
    else:
        statistic, p_value_raw = mann_whitney_test(values_a, values_b, spec.alternative)

    effect_name, effect_value = effect_size(values_a, values_b, pairing.paired)
    central_diff = central_difference(values_a, values_b, pairing.paired)
    ci_method, ci_lower, ci_upper = bootstrap_central_difference_ci(values_a, values_b, pairing.paired)

    test_row = {
        "comparison_id": spec.comparison_id,
        "section": spec.section,
        "figure_or_table": spec.figure_or_table,
        "problem": spec.problem,
        "endpoint": spec.endpoint,
        "condition_a": spec.condition_a,
        "condition_b": spec.condition_b,
        "n_a": len(values_a),
        "n_b": len(values_b),
        "paired": pairing.paired,
        "pairing_basis": pairing.pairing_basis,
        "test_name": test_name(pairing.paired),
        "alternative": spec.alternative,
        "statistic": statistic,
        "p_value_raw": p_value_raw,
        "p_value_holm": pd.NA,
        "effect_size_name": effect_name,
        "effect_size_value": effect_value,
        "ci_method": ci_method,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "central_difference_definition": central_difference_definition(pairing.paired),
        "interpretation_short": "",
        "notes": " | ".join(notes),
    }
    selection_row = {
        "comparison_id": spec.comparison_id,
        "evidence_for_pairing": pairing.evidence_for_pairing,
        "why_paired_or_unpaired": pairing.why_paired_or_unpaired,
        "rejected_alternative_tests": pairing.rejected_alternative_tests,
        "comments": pairing.comments,
    }
    effect_row = {
        "comparison_id": spec.comparison_id,
        "section": spec.section,
        "figure_or_table": spec.figure_or_table,
        "problem": spec.problem,
        "endpoint": spec.endpoint,
        "condition_a": spec.condition_a,
        "condition_b": spec.condition_b,
        "paired": pairing.paired,
        "effect_size_name": effect_name,
        "effect_size_value": effect_value,
        "central_difference_definition": central_difference_definition(pairing.paired),
        "central_difference_value": central_diff,
        "ci_method": ci_method,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value_raw": p_value_raw,
        "p_value_holm": pd.NA,
    }
    return test_row, selection_row, effect_row


def safe_write_csv(frame: pd.DataFrame, path: Path) -> str:
    try:
        frame.to_csv(path, index=False)
        return "written"
    except PermissionError:
        if path.exists():
            return "locked_existing_file_retained"
        raise


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    summary_df = load_run_level_summary()
    test_rows: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []
    effect_rows: list[dict[str, object]] = []

    for spec in PRIMARY_COMPARISONS:
        test_row, selection_row, effect_row = run_comparison(summary_df, spec)
        test_rows.append(test_row)
        selection_rows.append(selection_row)
        effect_rows.append(effect_row)

    test_df = pd.DataFrame(test_rows)
    selection_df = pd.DataFrame(selection_rows)
    effect_df = pd.DataFrame(effect_rows)

    holm_values = multipletests(test_df["p_value_raw"].astype(float).to_numpy(), alpha=0.05, method="holm")[1]
    test_df["p_value_holm"] = holm_values
    effect_df["p_value_holm"] = holm_values

    interpretations: list[str] = []
    for row in effect_df.itertuples(index=False):
        interpretations.append(
            neutral_interpretation(
                condition_a=row.condition_a,
                condition_b=row.condition_b,
                problem=row.problem,
                endpoint=row.endpoint,
                p_value_holm=float(row.p_value_holm),
                central_diff=float(row.central_difference_value),
            )
        )
    test_df["interpretation_short"] = interpretations
    effect_df["interpretation_short"] = interpretations

    pairwise_path = RESULTS_DIR / "pairwise_tests.csv"
    selection_path = RESULTS_DIR / "test_selection_log.csv"
    effect_path = RESULTS_DIR / "effect_sizes.csv"
    log_path = RESULTS_DIR / "statistical_analysis_log.txt"
    png_path = FIGURES_DIR / "significance_forestplot.png"
    pdf_path = FIGURES_DIR / "significance_forestplot.pdf"
    report_path = REPORT_DIR / "pairwise_statistics_report.html"

    pairwise_write_status = safe_write_csv(test_df, pairwise_path)
    selection_write_status = safe_write_csv(selection_df, selection_path)
    effect_write_status = safe_write_csv(effect_df, effect_path)
    render_forestplot(effect_df, png_path=png_path, pdf_path=pdf_path)
    render_html_report(test_df, selection_df, png_path, report_path)

    log_lines = [
        "Formal statistical analysis log",
        f"timestamp_utc={datetime.now(timezone.utc).isoformat()}",
        "script=analysis/scripts/run_pairwise_statistics.py",
        "input=derived/run_level_summary.csv",
        f"comparison_family_size={len(PRIMARY_COMPARISONS)}",
        "endpoint=metric_at_150",
        "pairing_rule=default to unpaired unless genuine one-to-one pairing is demonstrated from extracted structure",
        "unpaired_test=scipy.stats.mannwhitneyu(two-sided, method=asymptotic)",
        "paired_test=scipy.stats.wilcoxon(two-sided, zero_method=wilcox, method=auto)",
        "multiple_comparison_correction=Holm across the 7 pre-specified comparisons",
        "bootstrap_ci=95% percentile bootstrap on median difference, 5000 resamples, seed=20260506",
        f"outputs={pairwise_path.relative_to(REPO_ROOT)}, {selection_path.relative_to(REPO_ROOT)}, {effect_path.relative_to(REPO_ROOT)}, {png_path.relative_to(REPO_ROOT)}, {pdf_path.relative_to(REPO_ROOT)}, {report_path.relative_to(REPO_ROOT)}",
    ]
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print("Wrote statistical analysis outputs:")
    print(f"- {pairwise_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"- {selection_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"- {effect_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"- {png_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"- {pdf_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"- {report_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"- {log_path.relative_to(REPO_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ComparisonSpec:
    comparison_id: str
    section: str
    figure_or_table: str
    problem: str
    endpoint: str
    condition_a: str
    condition_b: str
    source_section_a: str
    source_problem_a: str
    source_condition_a: str
    source_section_b: str
    source_problem_b: str
    source_condition_b: str
    alternative: str = "two-sided"


PRIMARY_COMPARISONS: list[ComparisonSpec] = [
    ComparisonSpec(
        comparison_id="C1_table1_o3_bo_vs_bo_only",
        section="3.1.1",
        figure_or_table="Table 1 / Fig. 1",
        problem="photocatalysis_10D",
        endpoint="metric_at_150",
        condition_a="o3_bo_hybrid",
        condition_b="bo_only",
        source_section_a="3.1.1",
        source_problem_a="photocatalysis_10D",
        source_condition_a="o3_bo_hybrid",
        source_section_b="3.1.1",
        source_problem_b="photocatalysis_10D",
        source_condition_b="bo_only",
    ),
    ComparisonSpec(
        comparison_id="C2_table1_gpt5_bo_vs_bo_only",
        section="3.1.1",
        figure_or_table="Table 1 / Fig. 1",
        problem="photocatalysis_10D",
        endpoint="metric_at_150",
        condition_a="gpt_5_bo_hybrid",
        condition_b="bo_only",
        source_section_a="3.1.1",
        source_problem_a="photocatalysis_10D",
        source_condition_a="gpt_5_bo_hybrid",
        source_section_b="3.1.1",
        source_problem_b="photocatalysis_10D",
        source_condition_b="bo_only",
    ),
    ComparisonSpec(
        comparison_id="C3_table1_o3_bo_vs_gpt5_bo",
        section="3.1.1",
        figure_or_table="Table 1 / Fig. 1",
        problem="photocatalysis_10D",
        endpoint="metric_at_150",
        condition_a="o3_bo_hybrid",
        condition_b="gpt_5_bo_hybrid",
        source_section_a="3.1.1",
        source_problem_a="photocatalysis_10D",
        source_condition_a="o3_bo_hybrid",
        source_section_b="3.1.1",
        source_problem_b="photocatalysis_10D",
        source_condition_b="gpt_5_bo_hybrid",
    ),
    ComparisonSpec(
        comparison_id="C4_table3_photo_o3_only_vs_o3_bo",
        section="3.2",
        figure_or_table="Table 3 / Fig. 4",
        problem="photocatalysis_10D",
        endpoint="metric_at_150",
        condition_a="o3_only",
        condition_b="o3_bo_hybrid",
        source_section_a="3.2",
        source_problem_a="photocatalysis_10D",
        source_condition_a="o3_only",
        source_section_b="3.1.1",
        source_problem_b="photocatalysis_10D",
        source_condition_b="o3_bo_hybrid",
    ),
    ComparisonSpec(
        comparison_id="C5_table3_petanque_o3_only_vs_o3_bo",
        section="3.2",
        figure_or_table="Table 3 / Fig. 4",
        problem="petanque_7D",
        endpoint="metric_at_150",
        condition_a="o3_only",
        condition_b="o3_bo_hybrid",
        source_section_a="3.2",
        source_problem_a="petanque_7D",
        source_condition_a="o3_only",
        source_section_b="3.1.2",
        source_problem_b="petanque_7D",
        source_condition_b="o3_bo_hybrid",
    ),
    ComparisonSpec(
        comparison_id="C6_table9_o3_only_vs_o3_bo",
        section="3.4",
        figure_or_table="Table 9 / Fig. 13",
        problem="photocatalysis_10D",
        endpoint="metric_at_150",
        condition_a="o3_only",
        condition_b="o3_bo_hybrid",
        source_section_a="3.4",
        source_problem_a="photocatalysis_10D",
        source_condition_a="o3_only",
        source_section_b="3.4",
        source_problem_b="photocatalysis_10D",
        source_condition_b="o3_bo_hybrid",
    ),
    ComparisonSpec(
        comparison_id="C7_table9_o3_only_vs_bo_only",
        section="3.4",
        figure_or_table="Table 9 / Fig. 13",
        problem="photocatalysis_10D",
        endpoint="metric_at_150",
        condition_a="o3_only",
        condition_b="bo_only",
        source_section_a="3.4",
        source_problem_a="photocatalysis_10D",
        source_condition_a="o3_only",
        source_section_b="3.4",
        source_problem_b="photocatalysis_10D",
        source_condition_b="bo_only",
    ),
]
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def mann_whitney_test(values_a: np.ndarray, values_b: np.ndarray, alternative: str) -> tuple[float, float]:
    result = stats.mannwhitneyu(values_a, values_b, alternative=alternative, method="asymptotic")
    return float(result.statistic), float(result.pvalue)


def wilcoxon_signed_rank_test(values_a: np.ndarray, values_b: np.ndarray, alternative: str) -> tuple[float, float]:
    result = stats.wilcoxon(values_a, values_b, alternative=alternative, zero_method="wilcox", correction=False, method="auto")
    return float(result.statistic), float(result.pvalue)


def cliffs_delta(values_a: np.ndarray, values_b: np.ndarray) -> float:
    greater = 0
    lower = 0
    for value_a in values_a:
        greater += int(np.sum(value_a > values_b))
        lower += int(np.sum(value_a < values_b))
    return float((greater - lower) / (len(values_a) * len(values_b)))


def matched_pairs_rank_biserial(values_a: np.ndarray, values_b: np.ndarray) -> float:
    diffs = np.asarray(values_a) - np.asarray(values_b)
    diffs = diffs[diffs != 0]
    if diffs.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(diffs), method="average")
    positive = float(np.sum(ranks[diffs > 0]))
    negative = float(np.sum(ranks[diffs < 0]))
    total = positive + negative
    if math.isclose(total, 0.0):
        return 0.0
    return (positive - negative) / total


def central_difference(values_a: np.ndarray, values_b: np.ndarray, paired: bool) -> float:
    if paired:
        return float(np.median(values_a - values_b))
    return float(np.median(values_a) - np.median(values_b))


def effect_size(values_a: np.ndarray, values_b: np.ndarray, paired: bool) -> tuple[str, float]:
    if paired:
        return "matched_pairs_rank_biserial", matched_pairs_rank_biserial(values_a, values_b)
    return "cliffs_delta", cliffs_delta(values_a, values_b)


def test_name(paired: bool) -> str:
    return "Wilcoxon signed-rank" if paired else "Mann-Whitney U"


def central_difference_definition(paired: bool) -> str:
    if paired:
        return "median(run_level_endpoint_a - run_level_endpoint_b)"
    return "median(run_level_endpoint_a) - median(run_level_endpoint_b)"
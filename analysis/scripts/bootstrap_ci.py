from __future__ import annotations

import numpy as np

from nonparametric_tests import central_difference


def bootstrap_central_difference_ci(
    values_a: np.ndarray,
    values_b: np.ndarray,
    paired: bool,
    n_resamples: int = 5000,
    confidence_level: float = 0.95,
    seed: int = 20260506,
) -> tuple[str, float, float]:
    rng = np.random.default_rng(seed)
    values_a = np.asarray(values_a, dtype=float)
    values_b = np.asarray(values_b, dtype=float)
    samples = np.empty(n_resamples, dtype=float)

    if paired:
        indices = np.arange(len(values_a))
        for idx in range(n_resamples):
            boot_idx = rng.choice(indices, size=len(indices), replace=True)
            samples[idx] = central_difference(values_a[boot_idx], values_b[boot_idx], paired=True)
    else:
        indices_a = np.arange(len(values_a))
        indices_b = np.arange(len(values_b))
        for idx in range(n_resamples):
            boot_idx_a = rng.choice(indices_a, size=len(indices_a), replace=True)
            boot_idx_b = rng.choice(indices_b, size=len(indices_b), replace=True)
            samples[idx] = central_difference(values_a[boot_idx_a], values_b[boot_idx_b], paired=False)

    alpha = 1.0 - confidence_level
    lower = float(np.quantile(samples, alpha / 2.0))
    upper = float(np.quantile(samples, 1.0 - alpha / 2.0))
    return "percentile bootstrap (5000 resamples)", lower, upper
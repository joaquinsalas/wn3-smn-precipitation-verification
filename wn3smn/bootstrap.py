"""Initialization-block bootstrap.

Station-days are spatially and temporally dependent. Every bootstrap replicate
resamples complete forecast initializations with replacement, keeping all
stations and horizons of an initialization together, and recomputes ratios
(e.g. skill scores) from summed losses.
"""

from __future__ import annotations

import numpy as np


def block_sums(frame, columns: list[str], block_column: str = "init_utc"):
    """Per-block sums of ``columns`` and per-block case counts (sorted blocks)."""
    grouped = frame.groupby(block_column, sort=True)
    sums = grouped[columns].sum().to_numpy(float)
    counts = grouped.size().to_numpy(float)
    return sums, counts


def block_weights(n_blocks: int, replicates: int, seed: int) -> np.ndarray:
    """Replicate x block multiplicity matrix of a block bootstrap."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_blocks, size=(replicates, n_blocks))
    weights = np.zeros((replicates, n_blocks), dtype=np.int32)
    np.add.at(weights, (np.repeat(np.arange(replicates), n_blocks), draws.ravel()), 1)
    return weights


def resampled_totals(sums: np.ndarray, counts: np.ndarray, weights: np.ndarray):
    """Totals of each column and of the case count in every replicate."""
    return weights @ sums, weights @ counts


def percentile_interval(values: np.ndarray, level: float) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return float("nan"), float("nan")
    alpha = (1.0 - level) / 2.0
    lower, upper = np.quantile(finite, [alpha, 1.0 - alpha], method="linear")
    return float(lower), float(upper)

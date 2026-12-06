"""Verification scores: CRPS, WIS, interval coverage, Brier, ranks, contingency."""

from __future__ import annotations

import math

import numpy as np

from .constants import ENSEMBLE_MEMBERS, QUANTILE_LEVELS


def interval_score(observation, lower, upper, alpha: float):
    """Interval score of a central ``1 - alpha`` interval ``[lower, upper]``."""
    observation = np.asarray(observation, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    return (
        (upper - lower)
        + (2.0 / alpha) * (lower - observation) * (observation < lower)
        + (2.0 / alpha) * (observation - upper) * (observation > upper)
    )


def weighted_interval_score(observation, p10, p25, p50, p75, p90):
    """WIS with the median and the central 50% and 80% intervals (K = 2).

    WIS = [0.5 |y - p50| + 0.25 IS_0.50 + 0.10 IS_0.20] / 2.5
    """
    observation = np.asarray(observation, dtype=float)
    return (
        0.5 * np.abs(observation - np.asarray(p50, dtype=float))
        + 0.25 * interval_score(observation, p25, p75, 0.50)
        + 0.10 * interval_score(observation, p10, p90, 0.20)
    ) / 2.5


def crps_ensemble(members, observation, fair: bool = False):
    """Empirical (or fair) CRPS for a case x member matrix.

    Uses the sorted-member form of the pairwise term, which is exact:
    sum_{m,n} |x_m - x_n| = 2 sum_i (2i - M - 1) x_(i).
    """
    members = np.asarray(members, dtype=float)
    observation = np.asarray(observation, dtype=float)
    if members.ndim == 1:
        members = members[None, :]
        observation = np.atleast_1d(observation)
    count = members.shape[1]
    ordered = np.sort(members, axis=1)
    first = np.mean(np.abs(ordered - observation[:, None]), axis=1)
    coefficients = 2 * np.arange(1, count + 1) - count - 1
    pair_sum = 2.0 * np.sum(ordered * coefficients[None, :], axis=1)
    denominator = count * (count - 1) if fair and count > 1 else count * count
    return first - 0.5 * pair_sum / denominator


def ensemble_case_diagnostics(members, observation) -> dict[str, np.ndarray]:
    """Case-level diagnostics computed after member-wise accumulation."""
    members = np.asarray(members, dtype=float)
    observation = np.asarray(observation, dtype=float)
    if members.ndim != 2 or members.shape[1] != ENSEMBLE_MEMBERS:
        raise ValueError(
            f"Expected a case x member matrix with exactly {ENSEMBLE_MEMBERS} members"
        )
    if observation.shape != (members.shape[0],):
        raise ValueError("One observation per case is required")
    q10, q25, q50, q75, q90 = np.quantile(
        members, QUANTILE_LEVELS, axis=1, method="linear"
    )
    return {
        "ensemble_mean_mm": members.mean(axis=1),
        "ensemble_median_mm": np.median(members, axis=1),
        "p10_mm": q10,
        "p25_mm": q25,
        "p50_mm": q50,
        "p75_mm": q75,
        "p90_mm": q90,
        "crps_mm": crps_ensemble(members, observation, fair=False),
        "fair_crps_mm": crps_ensemble(members, observation, fair=True),
        "wis_mm": weighted_interval_score(observation, q10, q25, q50, q75, q90),
        "ensemble_spread_mm": np.std(members, axis=1, ddof=1),
        "central_50_covered": ((observation >= q25) & (observation <= q75)).astype(np.int8),
        "central_80_covered": ((observation >= q10) & (observation <= q90)).astype(np.int8),
    }


def exceedance_probability(members, threshold: float) -> np.ndarray:
    """Fraction of members whose accumulated total is >= ``threshold``."""
    return (np.asarray(members, dtype=float) >= threshold).mean(axis=1)


def brier_terms(probability, observed_event, members: int | None = None):
    """Per-case Brier terms; with ``members`` the fair finite-ensemble version."""
    probability = np.asarray(probability, dtype=float)
    observed_event = np.asarray(observed_event, dtype=float)
    raw = (probability - observed_event) ** 2
    if members is None:
        return raw
    return raw - probability * (1.0 - probability) / (members - 1)


def randomized_ranks(members, observation, rng: np.random.Generator) -> np.ndarray:
    """Observation rank among the members (0..M) with ties broken at random."""
    members = np.asarray(members, dtype=float)
    observation = np.asarray(observation, dtype=float)
    lower = np.sum(members < observation[:, None], axis=1)
    upper = np.sum(members <= observation[:, None], axis=1)
    return lower + np.floor(rng.random(len(observation)) * (upper - lower + 1)).astype(int)


def threshold_token(threshold: float) -> str:
    return format(threshold, "g").replace(".", "p")


def probability_column(threshold: float) -> str:
    return f"probability_ge_{threshold_token(threshold)}_mm"


def safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def deterministic_statistics(observation, forecast) -> dict[str, float]:
    observation = np.asarray(observation, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    if observation.shape != forecast.shape or observation.size == 0:
        raise ValueError("Observation and forecast must be non-empty arrays of equal shape")
    if not (np.all(np.isfinite(observation)) and np.all(np.isfinite(forecast))):
        raise ValueError("Non-finite values in deterministic verification")
    error = forecast - observation
    mse = float(np.mean(error**2))
    return {
        "n_cases": int(error.size),
        "bias_mm": float(error.mean()),
        "mae_mm": float(np.abs(error).mean()),
        "mse_mm2": mse,
        "rmse_mm": math.sqrt(mse),
        "mean_observation_mm": float(observation.mean()),
        "mean_forecast_mm": float(forecast.mean()),
    }


def contingency_statistics(observation, forecast, threshold: float) -> dict[str, float | int]:
    """2x2 contingency scores for the event ``amount >= threshold``."""
    observed = np.asarray(observation, dtype=float) >= threshold
    predicted = np.asarray(forecast, dtype=float) >= threshold
    hits = int(np.sum(observed & predicted))
    misses = int(np.sum(observed & ~predicted))
    false_alarms = int(np.sum(~observed & predicted))
    correct_negatives = int(np.sum(~observed & ~predicted))
    total = hits + misses + false_alarms + correct_negatives
    random_hits = safe_ratio((hits + misses) * (hits + false_alarms), total)
    return {
        "n_cases": total,
        "threshold_mm": float(threshold),
        "hits": hits,
        "misses": misses,
        "false_alarms": false_alarms,
        "correct_negatives": correct_negatives,
        "observed_event_frequency": safe_ratio(hits + misses, total),
        "forecast_event_frequency": safe_ratio(hits + false_alarms, total),
        "frequency_bias": safe_ratio(hits + false_alarms, hits + misses),
        "pod": safe_ratio(hits, hits + misses),
        "far": safe_ratio(false_alarms, hits + false_alarms),
        "csi": safe_ratio(hits, hits + misses + false_alarms),
        "ets": safe_ratio(hits - random_hits, hits + misses + false_alarms - random_hits),
    }


def skill(value: float, reference: float) -> float:
    """Skill of a negatively oriented score relative to a reference."""
    return 1.0 - value / reference if reference else float("nan")


def censor(values, threshold: float):
    """g_c(x) = x 1(x >= c): set amounts below the threshold to zero."""
    values = np.asarray(values, dtype=float)
    return np.where(values < threshold, 0.0, values)

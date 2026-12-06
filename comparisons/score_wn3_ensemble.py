#!/usr/bin/env python3
"""Score the accumulated 64-member WN3 ensemble against SMN gauges.

Input: the case partitions written by ``download/download_wn3_ensemble.py``.
The scored sample is the set of station-dates available at all four horizons.

Quantiles, mean, spread and event probabilities are computed from the 64
member-wise totals (linear interpolation between ordered members). Outputs
(``--output-root``):

* ``global_metrics.csv``            micro (equal-case) and macro (equal-station) scores
* ``station_metrics.csv``           per station and horizon (>= --minimum-cases)
* ``brier_by_threshold.csv``        empirical and fair Brier scores
* ``brier_by_station_threshold.csv``
* ``reliability.csv``               reliability-diagram bins (width 0.1)
* ``rank_histogram.csv``            randomized 65-bin rank histograms
* ``case_diagnostics.csv.gz``       member-free case table used downstream
* ``manifest.json``
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installation

from wn3smn.cli import DATA_ROOT, RESULTS_ROOT, positive_int, run_main  # noqa: E402
from wn3smn.constants import (  # noqa: E402
    AUDIT_COLUMNS,
    CASE_KEY_COLUMNS,
    ENSEMBLE_MEMBERS,
    HORIZONS,
    MEMBER_COLUMNS,
    MINIMUM_STATION_CASES,
    THRESHOLDS_MM,
    WN3_VARIABLE,
)
from wn3smn.io import (  # noqa: E402
    atomic_json,
    atomic_to_csv,
    case_files,
    check_against_requests,
    normalize_case_keys,
    output_record,
    read_partitions,
    utc_now,
)
from wn3smn.sample import select_common_four_horizons, validate_audit_columns  # noqa: E402
from wn3smn.scores import (  # noqa: E402
    brier_terms,
    ensemble_case_diagnostics,
    exceedance_probability,
    probability_column,
    randomized_ranks,
)

METRIC_COLUMNS = (
    "crps_mm", "fair_crps_mm", "wis_mm", "mean_bias_mm", "mean_mae_mm", "mean_rmse_mm",
    "median_bias_mm", "median_mae_mm", "central_50_coverage", "central_50_mean_width_mm",
    "central_80_coverage", "central_80_mean_width_mm", "ensemble_mean_spread_mm",
    "ensemble_rms_spread_mm", "spread_skill_ratio",
)
RANK_SEED = 20261103


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT / "wn3_ensemble",
                        help="Directory with cases/cases_*.csv.gz from the ensemble download.")
    parser.add_argument("--output-root", type=Path, default=RESULTS_ROOT / "wn3_ensemble")
    parser.add_argument("--minimum-cases", type=positive_int, default=MINIMUM_STATION_CASES)
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Score even if some required initializations are missing.")
    return parser.parse_args(argv)


def load_cases(files):
    frame = read_partitions(files)
    actual = {column for column in frame if column.startswith("member_")}
    if actual != set(MEMBER_COLUMNS):
        raise ValueError("The partitions do not contain exactly member_00_mm..member_63_mm")
    normalize_case_keys(frame, "WN3 ensemble")
    members = frame[list(MEMBER_COLUMNS)].to_numpy(float)
    if not np.all(np.isfinite(members)) or np.any(members < 0):
        raise ValueError("Missing, non-finite or negative member totals")
    observation = frame["observation_mm"].to_numpy(float)
    if not np.all(np.isfinite(observation)) or np.any(observation < 0):
        raise ValueError("Missing, non-finite or negative observations")
    validate_audit_columns(frame, "WN3 ensemble")
    return frame


def case_diagnostics(common):
    import pandas as pd

    members = common[list(MEMBER_COLUMNS)].to_numpy(float)
    observation = common["observation_mm"].to_numpy(float)
    columns = [*CASE_KEY_COLUMNS, "observation_mm", "station_latitude", "station_longitude",
               *[column for column in AUDIT_COLUMNS]]
    result = common[columns].reset_index(drop=True).copy()
    for name, values in ensemble_case_diagnostics(members, observation).items():
        result[name] = values
    for threshold in THRESHOLDS_MM:
        result[probability_column(threshold)] = exceedance_probability(members, threshold)
    return pd.DataFrame(result)


def metric_record(diagnostics) -> dict[str, object]:
    observation = diagnostics["observation_mm"].to_numpy(float)
    mean = diagnostics["ensemble_mean_mm"].to_numpy(float)
    median = diagnostics["ensemble_median_mm"].to_numpy(float)
    spread = diagnostics["ensemble_spread_mm"].to_numpy(float)
    rmse = float(np.sqrt(np.mean((mean - observation) ** 2)))
    rms_spread = float(np.sqrt(np.mean(spread**2)))
    return {
        "n_cases": len(diagnostics),
        "n_stations": int(diagnostics["station_id"].nunique()),
        "crps_mm": float(diagnostics["crps_mm"].mean()),
        "fair_crps_mm": float(diagnostics["fair_crps_mm"].mean()),
        "wis_mm": float(diagnostics["wis_mm"].mean()),
        "mean_bias_mm": float(np.mean(mean - observation)),
        "mean_mae_mm": float(np.mean(np.abs(mean - observation))),
        "mean_rmse_mm": rmse,
        "median_bias_mm": float(np.mean(median - observation)),
        "median_mae_mm": float(np.mean(np.abs(median - observation))),
        "central_50_coverage": float(diagnostics["central_50_covered"].mean()),
        "central_50_mean_width_mm": float((diagnostics["p75_mm"] - diagnostics["p25_mm"]).mean()),
        "central_80_coverage": float(diagnostics["central_80_covered"].mean()),
        "central_80_mean_width_mm": float((diagnostics["p90_mm"] - diagnostics["p10_mm"]).mean()),
        "ensemble_mean_spread_mm": float(spread.mean()),
        "ensemble_rms_spread_mm": rms_spread,
        "spread_skill_ratio": rms_spread / rmse if rmse > 0 else float("nan"),
    }


def station_and_global_metrics(diagnostics, minimum_cases: int):
    import pandas as pd

    station_rows = []
    for (station, horizon), group in diagnostics.groupby(["station_id", "nominal_horizon_h"], sort=True):
        if len(group) >= minimum_cases:
            station_rows.append({"station_id": station, "nominal_horizon_h": int(horizon), **metric_record(group)})
    stations = pd.DataFrame(station_rows)
    if stations.empty:
        raise ValueError(f"No station reaches {minimum_cases} common cases")
    global_rows = []
    for horizon, group in diagnostics.groupby("nominal_horizon_h", sort=True):
        global_rows.append({"aggregation": "micro_equal_case", "nominal_horizon_h": int(horizon),
                            **metric_record(group)})
        subset = stations[stations["nominal_horizon_h"] == horizon]
        macro = {"aggregation": "macro_equal_station", "nominal_horizon_h": int(horizon),
                 "n_cases": int(subset["n_cases"].sum()), "n_stations": int(len(subset))}
        macro.update({name: float(subset[name].mean()) for name in METRIC_COLUMNS})
        global_rows.append(macro)
    return stations, pd.DataFrame(global_rows)


def brier_tables(diagnostics, minimum_cases: int):
    import pandas as pd

    rows, reliability, station_rows = [], [], []
    for horizon, group in diagnostics.groupby("nominal_horizon_h", sort=True):
        observation = group["observation_mm"].to_numpy(float)
        for threshold in THRESHOLDS_MM:
            probability = group[probability_column(threshold)].to_numpy(float)
            event = (observation >= threshold).astype(float)
            raw = brier_terms(probability, event)
            fair = brier_terms(probability, event, ENSEMBLE_MEMBERS)
            rows.append({"nominal_horizon_h": int(horizon), "threshold_mm": threshold, "n_cases": len(event),
                         "observed_frequency": float(event.mean()), "brier_score": float(raw.mean()),
                         "fair_brier_score": float(fair.mean())})
            bins = np.minimum((probability * 10).astype(int), 9)
            for index in range(10):
                selected = bins == index
                if selected.any():
                    reliability.append({
                        "nominal_horizon_h": int(horizon), "threshold_mm": threshold, "probability_bin": index,
                        "bin_lower": index / 10, "bin_upper": (index + 1) / 10, "n_cases": int(selected.sum()),
                        "mean_forecast_probability": float(probability[selected].mean()),
                        "observed_relative_frequency": float(event[selected].mean()),
                    })
    for (station, horizon), group in diagnostics.groupby(["station_id", "nominal_horizon_h"], sort=True):
        if len(group) < minimum_cases:
            continue
        observation = group["observation_mm"].to_numpy(float)
        for threshold in THRESHOLDS_MM:
            probability = group[probability_column(threshold)].to_numpy(float)
            event = (observation >= threshold).astype(float)
            station_rows.append({
                "station_id": station, "nominal_horizon_h": int(horizon), "threshold_mm": threshold,
                "n_cases": len(group), "observed_frequency": float(event.mean()),
                "brier_score": float(brier_terms(probability, event).mean()),
                "fair_brier_score": float(brier_terms(probability, event, ENSEMBLE_MEMBERS).mean()),
            })
    return pd.DataFrame(rows), pd.DataFrame(station_rows), pd.DataFrame(reliability)


def rank_histogram(common):
    import pandas as pd

    rng = np.random.default_rng(RANK_SEED)
    records = []
    for horizon, group in common.groupby("nominal_horizon_h", sort=True):
        ranks = randomized_ranks(group[list(MEMBER_COLUMNS)].to_numpy(float),
                                 group["observation_mm"].to_numpy(float), rng)
        counts = np.bincount(ranks, minlength=ENSEMBLE_MEMBERS + 1)
        records += [{"nominal_horizon_h": int(horizon), "rank": rank, "count": int(count),
                     "relative_frequency": count / counts.sum()} for rank, count in enumerate(counts)]
    return pd.DataFrame(records)


def reconcile(diagnostics, brier, reliability, ranks) -> None:
    counts = diagnostics.groupby("nominal_horizon_h").size().to_dict()
    if set(counts) != set(HORIZONS) or len(set(counts.values())) != 1:
        raise ValueError(f"Unequal case counts across horizons: {counts}")
    for horizon, expected in counts.items():
        if int(ranks.loc[ranks["nominal_horizon_h"] == horizon, "count"].sum()) != expected:
            raise ValueError(f"Rank histogram does not reconcile at +{horizon} h")
        for threshold in THRESHOLDS_MM:
            selected = reliability[(reliability["nominal_horizon_h"] == horizon)
                                   & np.isclose(reliability["threshold_mm"], threshold)]
            if int(selected["n_cases"].sum()) != expected:
                raise ValueError(f"Reliability bins do not reconcile at +{horizon} h, {threshold:g} mm")
    for threshold in THRESHOLDS_MM:
        probability = diagnostics[probability_column(threshold)].to_numpy(float)
        if not np.allclose(probability * ENSEMBLE_MEMBERS, np.rint(probability * ENSEMBLE_MEMBERS), atol=1e-10):
            raise ValueError(f"Invalid member probabilities for {threshold:g} mm")


def main(argv=None) -> int:
    args = parse_args(argv)
    files = case_files(args.data_root, "WN3 ensemble")
    completeness = check_against_requests(args.data_root, files, args.allow_incomplete)
    print(f"Reading {len(files)} WN3 ensemble partitions...", flush=True)
    frame = load_cases(files)
    common = select_common_four_horizons(frame)
    del frame
    diagnostics = case_diagnostics(common)
    stations, global_metrics = station_and_global_metrics(diagnostics, args.minimum_cases)
    brier, station_brier, reliability = brier_tables(diagnostics, args.minimum_cases)
    ranks = rank_histogram(common)
    reconcile(diagnostics, brier, reliability, ranks)

    out = args.output_root
    outputs = {
        "global_metrics": atomic_to_csv(global_metrics, out / "global_metrics.csv"),
        "station_metrics": atomic_to_csv(stations, out / "station_metrics.csv"),
        "brier_by_threshold": atomic_to_csv(brier, out / "brier_by_threshold.csv"),
        "brier_by_station_threshold": atomic_to_csv(station_brier, out / "brier_by_station_threshold.csv"),
        "reliability": atomic_to_csv(reliability, out / "reliability.csv"),
        "rank_histogram": atomic_to_csv(ranks, out / "rank_histogram.csv"),
        "case_diagnostics": atomic_to_csv(diagnostics, out / "case_diagnostics.csv.gz", compression="gzip"),
    }
    atomic_json(out / "manifest.json", {
        "created_utc": utc_now(),
        "product": "WN3 accumulated 64-member ensemble",
        "variable": WN3_VARIABLE,
        "ensemble_members": ENSEMBLE_MEMBERS,
        "horizons_h": list(HORIZONS),
        "thresholds_mm": list(THRESHOLDS_MM),
        "threshold_event_definition": "total accumulated precipitation over the complete horizon",
        "quantile_method": "numpy linear empirical quantiles after member-wise accumulation",
        "wis_definition": "median plus central 50% and 80% intervals, denominator 2.5",
        "crps_definitions": {"crps_mm": "empirical ensemble CRPS", "fair_crps_mm": "fair CRPS (Ferro 2014)"},
        "sample_policy": "station-dates available at all four horizons",
        "minimum_cases_per_station": args.minimum_cases,
        "rank_histogram_seed": RANK_SEED,
        "input": {"data_root": str(args.data_root.resolve()), "partitions": len(files), **completeness},
        "sample": {
            "cases": len(diagnostics), "station_dates": len(diagnostics) // len(HORIZONS),
            "stations": int(diagnostics["station_id"].nunique()),
            "initializations": int(diagnostics["init_utc"].nunique()),
            "first_observation_date": str(diagnostics["observation_date"].min()),
            "last_observation_date": str(diagnostics["observation_date"].max()),
        },
        "outputs": {name: output_record(path) for name, path in outputs.items()},
    })
    print(global_metrics.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_main(main))

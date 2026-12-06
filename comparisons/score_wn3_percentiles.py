#!/usr/bin/env python3
"""Score the Earth Engine WN3 percentile-sum product against SMN gauges.

Input: the case partitions written by ``download/download_wn3_percentiles.py``
(summed hourly mean and p10, p25, p50, p75, p90). Only five quantiles are
available, so the product is scored with WIS, interval coverage and width and
with the deterministic errors of the summed mean and median; CRPS, Brier
scores and rank histograms are not computed.

The scored sample is the product's own set of station-dates available at all
four horizons. Values are never modified; adjacent-quantile inversions are
reported in the manifest.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installation

from wn3smn.cli import DATA_ROOT, RESULTS_ROOT, positive_int, run_main  # noqa: E402
from wn3smn.constants import (  # noqa: E402
    HORIZONS,
    MINIMUM_STATION_CASES,
    QUANTILE_NAMES,
    WN3_EE_BANDS,
    WN3_EE_COLLECTION,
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
from wn3smn.scores import weighted_interval_score  # noqa: E402

METRIC_COLUMNS = (
    "wis_mm", "mean_bias_mm", "mean_mae_mm", "mean_rmse_mm", "median_bias_mm", "median_mae_mm",
    "central_50_coverage", "central_50_mean_width_mm", "central_80_coverage", "central_80_mean_width_mm",
)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT / "wn3_percentiles")
    parser.add_argument("--output-root", type=Path, default=RESULTS_ROOT / "wn3_percentiles")
    parser.add_argument("--minimum-cases", type=positive_int, default=MINIMUM_STATION_CASES)
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args(argv)


def load_cases(files):
    frame = read_partitions(files)
    missing = [name for name in WN3_EE_BANDS if name not in frame]
    if missing:
        raise ValueError(f"Percentile partitions lack columns {missing}")
    normalize_case_keys(frame, "WN3 percentile sum")
    values = frame[list(WN3_EE_BANDS)].to_numpy(float)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Missing, non-finite or negative percentile sums")
    validate_audit_columns(frame, "WN3 percentile sum")
    return frame


def monotonicity_report(frame) -> dict[str, object]:
    quantiles = frame[[f"{name}_mm" for name in QUANTILE_NAMES]].to_numpy(float)
    inversions = np.maximum(-np.diff(quantiles, axis=1), 0.0)
    return {"required_order": "p10 <= p25 <= p50 <= p75 <= p90",
            "rows_with_inversion": int(np.any(inversions > 0, axis=1).sum()),
            "inverted_pairs": int((inversions > 0).sum()),
            "max_inversion_mm": float(inversions.max(initial=0.0)),
            "values_modified": False}


def metric_record(group) -> dict[str, object]:
    observation = group["observation_mm"].to_numpy(float)
    mean = group["mean_mm"].to_numpy(float)
    p10, p25, p50, p75, p90 = (group[f"{name}_mm"].to_numpy(float) for name in QUANTILE_NAMES)
    return {
        "n_cases": len(group),
        "n_stations": int(group["station_id"].nunique()),
        "wis_mm": float(weighted_interval_score(observation, p10, p25, p50, p75, p90).mean()),
        "mean_bias_mm": float(np.mean(mean - observation)),
        "mean_mae_mm": float(np.mean(np.abs(mean - observation))),
        "mean_rmse_mm": float(np.sqrt(np.mean((mean - observation) ** 2))),
        "median_bias_mm": float(np.mean(p50 - observation)),
        "median_mae_mm": float(np.mean(np.abs(p50 - observation))),
        "central_50_coverage": float(np.mean((observation >= p25) & (observation <= p75))),
        "central_50_mean_width_mm": float(np.mean(p75 - p25)),
        "central_80_coverage": float(np.mean((observation >= p10) & (observation <= p90))),
        "central_80_mean_width_mm": float(np.mean(p90 - p10)),
    }


def main(argv=None) -> int:
    import pandas as pd

    args = parse_args(argv)
    files = case_files(args.data_root, "WN3 percentile")
    completeness = check_against_requests(args.data_root, files, args.allow_incomplete)
    frame = load_cases(files)
    monotonicity = monotonicity_report(frame)
    common = select_common_four_horizons(frame)

    station_rows = []
    for (station, horizon), group in common.groupby(["station_id", "nominal_horizon_h"], sort=True):
        if len(group) >= args.minimum_cases:
            station_rows.append({"station_id": station, "nominal_horizon_h": int(horizon), **metric_record(group)})
    stations = pd.DataFrame(station_rows)
    if stations.empty:
        raise ValueError(f"No station reaches {args.minimum_cases} common cases")
    global_rows = []
    for horizon, group in common.groupby("nominal_horizon_h", sort=True):
        global_rows.append({"aggregation": "micro_equal_case", "nominal_horizon_h": int(horizon),
                            **metric_record(group)})
        subset = stations[stations["nominal_horizon_h"] == horizon]
        global_rows.append({"aggregation": "macro_equal_station", "nominal_horizon_h": int(horizon),
                            "n_cases": int(subset["n_cases"].sum()), "n_stations": int(len(subset)),
                            **{name: float(subset[name].mean()) for name in METRIC_COLUMNS}})
    global_metrics = pd.DataFrame(global_rows)

    out = args.output_root
    keep = ["station_id", "observation_date", "nominal_horizon_h", "init_utc", "observation_mm",
            "station_latitude", "station_longitude", *WN3_EE_BANDS]
    outputs = {
        "global_metrics": atomic_to_csv(global_metrics, out / "global_metrics.csv"),
        "station_metrics": atomic_to_csv(stations, out / "station_metrics.csv"),
        "common_cases": atomic_to_csv(common[keep], out / "common_cases.csv.gz", compression="gzip"),
    }
    atomic_json(out / "manifest.json", {
        "created_utc": utc_now(),
        "product": "WN3 Earth Engine percentile sum",
        "source": WN3_EE_COLLECTION,
        "bands": WN3_EE_BANDS,
        "warning": ("accumulated quantiles are sums of hourly marginal quantiles (comonotonic "
                    "approximation), not quantiles of the accumulated ensemble"),
        "horizon_windows": {str(h): f"lead hours 1-{h}" for h in HORIZONS},
        "sample_policy": "station-dates available at all four horizons (product's own sample)",
        "minimum_cases_per_station": args.minimum_cases,
        "percentile_monotonicity": monotonicity,
        "input": {"data_root": str(args.data_root.resolve()), "partitions": len(files), **completeness},
        "sample": {"cases": len(common), "station_dates": len(common) // len(HORIZONS),
                   "stations": int(common["station_id"].nunique()),
                   "initializations": int(common["init_utc"].nunique())},
        "outputs": {name: output_record(path) for name, path in outputs.items()},
    })
    print(global_metrics.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_main(main))

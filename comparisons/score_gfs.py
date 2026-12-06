#!/usr/bin/env python3
"""Score the deterministic GFS precipitation against SMN gauges.

Input: case partitions written by ``download/download_gfs.py extract``. The
scored sample is GFS's own set of station-dates available at all four
horizons. GFS is a single forecast, so it is scored with bias, MAE, RMSE and
contingency (categorical) measures. Paired comparisons with WN3 are made by
``compare_gfs_wn3.py``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installation

from wn3smn.cli import DATA_ROOT, RESULTS_ROOT, positive_int, run_main  # noqa: E402
from wn3smn.constants import GFS_MODEL, GFS_UNITS_MM, HORIZONS, MINIMUM_STATION_CASES, THRESHOLDS_MM  # noqa: E402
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
from wn3smn.scores import contingency_statistics, deterministic_statistics  # noqa: E402

DETERMINISTIC = ("bias_mm", "mae_mm", "rmse_mm", "mean_observation_mm", "mean_forecast_mm")
CATEGORICAL = ("observed_event_frequency", "forecast_event_frequency", "frequency_bias", "pod", "far", "csi", "ets")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT / "gfs")
    parser.add_argument("--output-root", type=Path, default=RESULTS_ROOT / "gfs")
    parser.add_argument("--minimum-cases", type=positive_int, default=MINIMUM_STATION_CASES)
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args(argv)


def load_cases(files):
    frame = read_partitions(files)
    required = {"observation_mm", "gfs_mm", "gfs_accumulation_start_h", "gfs_accumulation_end_h", "gfs_units"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"GFS partitions lack columns {missing}")
    normalize_case_keys(frame, "GFS")
    values = frame[["observation_mm", "gfs_mm"]].to_numpy(float)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Missing, non-finite or negative GFS or observed amounts")
    if (frame["gfs_accumulation_start_h"].astype(int) != 0).any() or \
            (frame["gfs_accumulation_end_h"].astype(int) != frame["nominal_horizon_h"]).any():
        raise ValueError("GFS accumulation intervals differ from 0-H")
    units = {str(value).lower().replace(" ", "") for value in frame["gfs_units"].unique()}
    if not units <= set(GFS_UNITS_MM):
        raise ValueError(f"Unexpected GFS units {sorted(units)}")
    validate_audit_columns(frame, "GFS")
    return frame


def main(argv=None) -> int:
    import pandas as pd

    args = parse_args(argv)
    files = case_files(args.data_root, "GFS")
    completeness = check_against_requests(args.data_root, files, args.allow_incomplete)
    common = select_common_four_horizons(load_cases(files))

    station_rows, station_categories = [], []
    for (station, horizon), group in common.groupby(["station_id", "nominal_horizon_h"], sort=True):
        if len(group) < args.minimum_cases:
            continue
        observation, forecast = group["observation_mm"].to_numpy(float), group["gfs_mm"].to_numpy(float)
        station_rows.append({"station_id": station, "nominal_horizon_h": int(horizon),
                             **deterministic_statistics(observation, forecast)})
        for threshold in THRESHOLDS_MM:
            station_categories.append({"station_id": station, "nominal_horizon_h": int(horizon),
                                       **contingency_statistics(observation, forecast, threshold)})
    if not station_rows:
        raise ValueError("No station reaches --minimum-cases")
    stations = pd.DataFrame(station_rows)
    station_categorical = pd.DataFrame(station_categories)

    global_rows, global_categories = [], []
    for horizon, group in common.groupby("nominal_horizon_h", sort=True):
        observation, forecast = group["observation_mm"].to_numpy(float), group["gfs_mm"].to_numpy(float)
        global_rows.append({"aggregation": "micro_equal_case", "nominal_horizon_h": int(horizon),
                            "n_stations": int(group["station_id"].nunique()),
                            **deterministic_statistics(observation, forecast)})
        subset = stations[stations["nominal_horizon_h"] == horizon]
        global_rows.append({"aggregation": "macro_equal_station", "nominal_horizon_h": int(horizon),
                            "n_cases": int(subset["n_cases"].sum()), "n_stations": int(len(subset)),
                            **{name: float(subset[name].mean()) for name in DETERMINISTIC}})
        for threshold in THRESHOLDS_MM:
            global_categories.append({"aggregation": "micro_equal_case", "nominal_horizon_h": int(horizon),
                                      "n_stations": int(group["station_id"].nunique()),
                                      **contingency_statistics(observation, forecast, threshold)})
            local = station_categorical[(station_categorical["nominal_horizon_h"] == horizon)
                                        & np.isclose(station_categorical["threshold_mm"], threshold)]
            global_categories.append({
                "aggregation": "macro_equal_station", "nominal_horizon_h": int(horizon), "threshold_mm": threshold,
                "n_cases": int(local["n_cases"].sum()), "n_stations": int(len(local)),
                **{name: int(local[name].sum()) for name in ("hits", "misses", "false_alarms", "correct_negatives")},
                **{name: float(local[name].mean(skipna=True)) for name in CATEGORICAL},
            })

    out = args.output_root
    outputs = {
        "global_metrics": atomic_to_csv(pd.DataFrame(global_rows), out / "global_metrics.csv"),
        "station_metrics": atomic_to_csv(stations, out / "station_metrics.csv"),
        "global_categorical": atomic_to_csv(pd.DataFrame(global_categories), out / "global_categorical.csv"),
        "station_categorical": atomic_to_csv(station_categorical, out / "station_categorical.csv"),
    }
    atomic_json(out / "manifest.json", {
        "created_utc": utc_now(), "model": GFS_MODEL, "grid_degrees": 0.25,
        "variable": "APCP surface running accumulation 0-H", "horizons_h": list(HORIZONS),
        "thresholds_mm": list(THRESHOLDS_MM),
        "spatial_matching": "nearest 0.25 degree grid point, no interpolation",
        "sample_policy": "station-dates available at all four horizons (GFS's own sample)",
        "minimum_cases_per_station": args.minimum_cases,
        "station_grid_distance_km": {
            "median": float(common.drop_duplicates("station_id")["gfs_grid_distance_km"].median()),
            "maximum": float(common["gfs_grid_distance_km"].max()),
        },
        "input": {"data_root": str(args.data_root.resolve()), "partitions": len(files), **completeness},
        "sample": {"cases": len(common), "station_dates": len(common) // len(HORIZONS),
                   "stations": int(common["station_id"].nunique()),
                   "initializations": int(common["init_utc"].nunique())},
        "outputs": {name: output_record(path) for name, path in outputs.items()},
    })
    print(pd.DataFrame(global_rows).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_main(main))

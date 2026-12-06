#!/usr/bin/env python3
"""Paired comparison of the two WN3 constructions on identical cases.

* Member-wise: quantiles of the 64 member-wise totals (``case_diagnostics.csv.gz``
  from ``score_wn3_ensemble.py``).
* Percentile sum: Earth Engine sums of hourly p10..p90 and mean (partitions
  from ``download_wn3_percentiles.py``).

Cases are matched one-to-one by station, observation date and horizon; the
observation, initialization and observation/forecast windows must agree, and
only station-dates present at all four horizons in both products are kept.

The documented order p10 <= p25 <= p50 <= p75 <= p90 must hold for the
percentile sums. Values are never sorted or modified. With the default
policy ``exclude-station-date`` every horizon of a station-date with an
inversion larger than the numerical tolerance is removed from the paired
sample and listed in ``percentile_monotonicity_exclusions.csv``; ``error``
stops instead.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installation

from wn3smn.cli import DATA_ROOT, PAPER_ROOT, RESULTS_ROOT, nonnegative_float, positive_int, run_main  # noqa: E402
from wn3smn.constants import (  # noqa: E402
    AUDIT_COLUMNS,
    CASE_KEY_COLUMNS,
    DEFAULT_YEAR,
    ENSEMBLE_MEMBERS,
    HORIZONS,
    MINIMUM_STATION_CASES,
    QUANTILE_NAMES,
    WN3_EE_BANDS,
)
from wn3smn.io import (  # noqa: E402
    atomic_json,
    atomic_to_csv,
    case_files,
    normalize_case_keys,
    output_record,
    read_partitions,
    utc_now,
)
from wn3smn.latex import integer, macro_file, number, tabular  # noqa: E402
from wn3smn.plotting import plt, save_figure  # noqa: E402
from wn3smn.sample import strict_pair, validate_audit_columns, verify_paired_audit, verify_paired_observations  # noqa: E402
from wn3smn.scores import weighted_interval_score  # noqa: E402

GENERATOR = "comparisons/compare_ensemble_vs_percentiles.py"
POLICIES = ("exclude-station-date", "error")
METRICS = ("wis_mm", "mean_bias_mm", "mean_mae_mm", "mean_rmse_mm", "median_bias_mm", "median_mae_mm",
           "central_50_coverage", "central_50_mean_width_mm", "central_80_coverage", "central_80_mean_width_mm")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ensemble-results", type=Path, default=RESULTS_ROOT / "wn3_ensemble",
                        help="Directory with case_diagnostics.csv.gz (score_wn3_ensemble.py).")
    parser.add_argument("--percentile-data-root", type=Path, default=DATA_ROOT / "wn3_percentiles")
    parser.add_argument("--output-root", type=Path, default=RESULTS_ROOT / "ensemble_vs_percentiles")
    parser.add_argument("--figure-output", type=Path, default=PAPER_ROOT / "figures")
    parser.add_argument("--latex-output", type=Path, default=PAPER_ROOT / "generated")
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR, help="Suffix of the figure names.")
    parser.add_argument("--minimum-cases", type=positive_int, default=MINIMUM_STATION_CASES)
    parser.add_argument("--observation-tolerance-mm", type=nonnegative_float, default=1e-6)
    parser.add_argument("--monotonicity-tolerance-mm", type=nonnegative_float, default=1e-8,
                        help="Largest inversion attributed to floating-point round-off (default: 1e-8 mm).")
    parser.add_argument("--nonmonotone-percentile-policy", choices=POLICIES, default="exclude-station-date")
    parser.add_argument("--dpi", type=positive_int, default=300)
    return parser.parse_args(argv)


def load_ensemble(path: Path):
    import pandas as pd

    frame = pd.read_csv(path, dtype={"station_id": str})
    required = {*CASE_KEY_COLUMNS, "observation_mm", "ensemble_mean_mm", *AUDIT_COLUMNS,
                *[f"{name}_mm" for name in QUANTILE_NAMES]}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path} lacks columns {missing}")
    return normalize_case_keys(frame, "WN3 ensemble")


def load_percentiles(files, tolerance: float, policy: str):
    import pandas as pd

    frame = read_partitions(files)
    missing = [name for name in WN3_EE_BANDS if name not in frame]
    if missing:
        raise ValueError(f"Percentile partitions lack {missing}")
    normalize_case_keys(frame, "WN3 percentile sum")
    validate_audit_columns(frame, "WN3 percentile sum")
    values = frame[list(WN3_EE_BANDS)].to_numpy(float)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Invalid percentile sums")
    columns = [f"{name}_mm" for name in QUANTILE_NAMES]
    quantiles = frame[columns].to_numpy(float)
    inversions = np.maximum(-np.diff(quantiles, axis=1), 0.0)
    substantive = inversions > tolerance
    report = {
        "required_order": "p10 <= p25 <= p50 <= p75 <= p90", "tolerance_mm": tolerance, "policy": policy,
        "values_modified": False, "row_count": int(len(frame)),
        "inversion_row_count": int(substantive.any(axis=1).sum()),
        "inversion_pair_count": int(substantive.sum()),
        "tolerated_roundoff_pair_count": int(((inversions > 0) & ~substantive).sum()),
        "max_inversion_mm": float(inversions.max(initial=0.0)),
    }
    records = []
    for row, pair in np.argwhere(substantive):
        source = frame.iloc[int(row)]
        records.append({**{key: source[key] for key in CASE_KEY_COLUMNS}, "init_utc": source["init_utc"],
                        **{column: float(source[column]) for column in columns},
                        "offending_pair": f"{QUANTILE_NAMES[pair]}->{QUANTILE_NAMES[pair + 1]}",
                        "inversion_mm": float(inversions[row, pair])})
    exclusions = pd.DataFrame(records, columns=[*CASE_KEY_COLUMNS, "init_utc", *columns, "offending_pair",
                                                "inversion_mm"])
    excluded = np.zeros(len(frame), dtype=bool)
    if substantive.any():
        if policy == "error":
            raise ValueError(f"Percentile sums are not monotone beyond {tolerance:g} mm: {json.dumps(report)}")
        affected = frame.loc[substantive.any(axis=1), ["station_id", "observation_date"]].drop_duplicates()
        excluded = pd.MultiIndex.from_frame(frame[["station_id", "observation_date"]]).isin(
            pd.MultiIndex.from_frame(affected))
        report.update({"excluded_station_date_count": int(len(affected)),
                       "excluded_case_row_count": int(excluded.sum())})
        print(f"WARNING: excluded {len(affected)} station-date(s) ({int(excluded.sum())} rows) with "
              "percentile inversions; values were not modified", file=sys.stderr, flush=True)
    else:
        report.update({"excluded_station_date_count": 0, "excluded_case_row_count": 0})
    return frame.loc[~np.asarray(excluded)].reset_index(drop=True), report, exclusions


def build_cases(raw, percentile):
    observation = raw["observation_mm"].to_numpy(float)
    result = raw[[*CASE_KEY_COLUMNS, "init_utc", "observation_mm", "station_latitude", "station_longitude"]].copy()
    products = {
        "raw": (raw, "ensemble_mean_mm", [f"{name}_mm" for name in QUANTILE_NAMES]),
        "percentile_sum": (percentile, "mean_mm", [f"{name}_mm" for name in QUANTILE_NAMES]),
    }
    for prefix, (frame, mean_column, quantile_columns) in products.items():
        q = frame[quantile_columns].to_numpy(float)
        mean = frame[mean_column].to_numpy(float)
        for index, name in enumerate(QUANTILE_NAMES):
            result[f"{prefix}_{name}_mm"] = q[:, index]
        result[f"{prefix}_mean_mm"] = mean
        result[f"{prefix}_wis_mm"] = weighted_interval_score(observation, *q.T)
        result[f"{prefix}_mean_error_mm"] = mean - observation
        result[f"{prefix}_median_error_mm"] = q[:, 2] - observation
        result[f"{prefix}_central_50_covered"] = ((observation >= q[:, 1]) & (observation <= q[:, 3])).astype(np.int8)
        result[f"{prefix}_central_80_covered"] = ((observation >= q[:, 0]) & (observation <= q[:, 4])).astype(np.int8)
        result[f"{prefix}_central_50_width_mm"] = q[:, 3] - q[:, 1]
        result[f"{prefix}_central_80_width_mm"] = q[:, 4] - q[:, 0]
    result["raw_minus_percentile_wis_mm"] = result["raw_wis_mm"] - result["percentile_sum_wis_mm"]
    if not np.all(np.isfinite(result.select_dtypes(include=[np.number]).to_numpy(float))):
        raise ValueError("Non-finite derived values")
    return result


def product_metrics(group, prefix: str) -> dict[str, float]:
    observation = group["observation_mm"].to_numpy(float)
    mean_error = group[f"{prefix}_mean_error_mm"].to_numpy(float)
    median_error = group[f"{prefix}_median_error_mm"].to_numpy(float)
    return {
        "wis_mm": float(group[f"{prefix}_wis_mm"].mean()),
        "mean_bias_mm": float(mean_error.mean()),
        "mean_mae_mm": float(np.abs(mean_error).mean()),
        "mean_rmse_mm": float(np.sqrt(np.mean(mean_error**2))),
        "median_bias_mm": float(median_error.mean()),
        "median_mae_mm": float(np.abs(median_error).mean()),
        "central_50_coverage": float(group[f"{prefix}_central_50_covered"].mean()),
        "central_50_mean_width_mm": float(group[f"{prefix}_central_50_width_mm"].mean()),
        "central_80_coverage": float(group[f"{prefix}_central_80_covered"].mean()),
        "central_80_mean_width_mm": float(group[f"{prefix}_central_80_width_mm"].mean()),
    } if len(observation) else {}


def paired_record(group) -> dict[str, object]:
    raw, percentile = product_metrics(group, "raw"), product_metrics(group, "percentile_sum")
    record: dict[str, object] = {"n_cases": len(group), "n_stations": int(group["station_id"].nunique())}
    for metric in METRICS:
        record[f"raw_{metric}"] = raw[metric]
        record[f"percentile_sum_{metric}"] = percentile[metric]
        record[f"raw_minus_percentile_{metric}"] = raw[metric] - percentile[metric]
    return record


def aggregate(cases, minimum_cases: int):
    import pandas as pd

    station_rows = [{"station_id": station, "nominal_horizon_h": int(horizon), **paired_record(group)}
                    for (station, horizon), group in cases.groupby(["station_id", "nominal_horizon_h"], sort=True)
                    if len(group) >= minimum_cases]
    stations = pd.DataFrame(station_rows)
    if stations.empty:
        raise ValueError("No station reaches --minimum-cases")
    value_columns = [c for c in stations if c.startswith(("raw_", "percentile_sum_"))]
    rows = []
    for horizon, group in cases.groupby("nominal_horizon_h", sort=True):
        rows.append({"aggregation": "micro_equal_case", "nominal_horizon_h": int(horizon), **paired_record(group)})
        subset = stations[stations["nominal_horizon_h"] == horizon]
        rows.append({"aggregation": "macro_equal_station", "nominal_horizon_h": int(horizon),
                     "n_cases": int(subset["n_cases"].sum()), "n_stations": int(len(subset)),
                     **{column: float(subset[column].mean()) for column in value_columns}})
    return stations, pd.DataFrame(rows)


def figure(global_table, output: Path, year: int, dpi: int) -> list[Path]:
    micro = global_table[global_table["aggregation"] == "micro_equal_case"].sort_values("nominal_horizon_h")
    x = micro["nominal_horizon_h"].to_numpy(int)
    raw_color, percentile_color = "#146c94", "#c65d21"
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(x, micro["raw_wis_mm"], "o-", color=raw_color, label="Accumulated members")
    ax.plot(x, micro["percentile_sum_wis_mm"], "s-", color=percentile_color, label="Sum of hourly percentiles")
    ax.set(ylabel="WIS (mm)", title="Paired weighted interval score")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[0, 1]
    for prefix, color, marker, label in (("raw", raw_color, "o", "Members"),
                                         ("percentile_sum", percentile_color, "s", "Percentile sum")):
        ax.plot(x, micro[f"{prefix}_mean_mae_mm"], f"{marker}-", color=color, label=f"{label} MAE")
        ax.plot(x, micro[f"{prefix}_mean_rmse_mm"], f"{marker}--", color=color, label=f"{label} RMSE")
    ax.set(ylabel="Error (mm)", title="Ensemble-mean deterministic error")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    ax = axes[1, 0]
    ax.axhline(0.5, color="0.55", linewidth=1, linestyle=":")
    ax.axhline(0.8, color="0.55", linewidth=1, linestyle="--")
    for prefix, color, marker, label in (("raw", raw_color, "o", "Members"),
                                         ("percentile_sum", percentile_color, "s", "Percentile sum")):
        ax.plot(x, micro[f"{prefix}_central_50_coverage"], f"{marker}-", color=color, label=f"{label} 50%")
        ax.plot(x, micro[f"{prefix}_central_80_coverage"], f"{marker}--", color=color, label=f"{label} 80%")
    ax.set(ylim=(0, 1), ylabel="Empirical coverage", title="Central-interval calibration")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    ax = axes[1, 1]
    for prefix, color, marker, label in (("raw", raw_color, "o", "Members"),
                                         ("percentile_sum", percentile_color, "s", "Percentile sum")):
        ax.plot(x, micro[f"{prefix}_central_50_mean_width_mm"], f"{marker}-", color=color, label=f"{label} 50%")
        ax.plot(x, micro[f"{prefix}_central_80_mean_width_mm"], f"{marker}--", color=color, label=f"{label} 80%")
    ax.set(ylabel="Mean interval width (mm)", title="Central-interval sharpness")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    for ax in axes.flat:
        ax.set_xticks(x)
        ax.set_xlabel("Forecast horizon (h)")
        ax.grid(axis="y", color="0.9", linewidth=0.7)
    return save_figure(fig, output, f"raw_vs_percentile_{year}", dpi)


def write_latex(global_table, report, cases, station_dates: int, output: Path) -> list[Path]:
    micro = global_table[global_table["aggregation"] == "micro_equal_case"].sort_values("nominal_horizon_h")
    header = [
        r"Horizon & Members WIS & Percentile-sum WIS & $\Delta$WIS & Members 80\% cov. & Percentile-sum 80\% cov. \\",
    ]
    body = [
        f"{int(row.nominal_horizon_h)} h & {number(row.raw_wis_mm)} & {number(row.percentile_sum_wis_mm)} & "
        f"{number(row.raw_minus_percentile_wis_mm)} & {number(row.raw_central_80_coverage)} & "
        f"{number(row.percentile_sum_central_80_coverage)} \\\\"
        for row in micro.itertuples(index=False)
    ]
    table = tabular(output / "table_raw_vs_percentile.tex", GENERATOR, "cccccc", header, body,
                    "Delta is member-wise minus percentile-sum WIS; lower WIS is better.")
    macros = macro_file(output / "report_values_raw_vs_percentile.tex", GENERATOR, [
        ("RawVsPercentileCases", integer(len(cases))),
        ("RawVsPercentileStationDates", integer(station_dates)),
        ("RawVsPercentileStations", integer(cases["station_id"].nunique())),
        ("PercentileCrossingRows", integer(report["inversion_row_count"])),
        ("PercentileCrossingPairs", integer(report["inversion_pair_count"])),
        ("PercentileCrossingStationDates", integer(report["excluded_station_date_count"])),
        ("PercentileCrossingExcludedRows", integer(report["excluded_case_row_count"])),
        ("PercentileCrossingMaximumMM", number(report["max_inversion_mm"])),
    ])
    return [table, macros]


def main(argv=None) -> int:
    args = parse_args(argv)
    raw = load_ensemble(args.ensemble_results / "case_diagnostics.csv.gz")
    percentile_files = case_files(args.percentile_data_root, "WN3 percentile")
    percentile, report, exclusions = load_percentiles(
        percentile_files, args.monotonicity_tolerance_mm, args.nonmonotone_percentile_policy)
    raw_strict, percentile_strict, initial_matches, station_dates = strict_pair(raw, percentile)
    verify_paired_observations(raw_strict, percentile_strict, args.observation_tolerance_mm, ("members", "percentiles"))
    verify_paired_audit(raw_strict, percentile_strict)
    cases = build_cases(raw_strict, percentile_strict)
    counts = cases.groupby("nominal_horizon_h").size()
    if set(counts.index) != set(HORIZONS) or (counts != station_dates).any():
        raise AssertionError(f"Paired horizon counts do not reconcile: {counts.to_dict()}")
    stations, global_table = aggregate(cases, args.minimum_cases)

    out = args.output_root
    outputs = {
        "cases": atomic_to_csv(cases, out / "cases.csv.gz", compression="gzip"),
        "station": atomic_to_csv(stations, out / "station_comparison.csv"),
        "global": atomic_to_csv(global_table, out / "global_comparison.csv"),
        "exclusions": atomic_to_csv(exclusions, out / "percentile_monotonicity_exclusions.csv"),
    }
    paths = figure(global_table, args.figure_output, args.year, args.dpi)
    paths += write_latex(global_table, report, cases, station_dates, args.latex_output)
    for path in paths:
        outputs[path.name] = path
    atomic_json(out / "manifest.json", {
        "created_utc": utc_now(),
        "member_count": ENSEMBLE_MEMBERS,
        "member_quantiles": "numpy.quantile(method='linear') after member-wise accumulation",
        "percentile_product": "Earth Engine sums of hourly marginal quantiles (comonotonic approximation)",
        "wis_definition": "median plus central 50% and 80% intervals; denominator 2.5",
        "matching_policy": ("one-to-one join by station, date and horizon; identical observation, "
                            "initialization and windows; station-dates with all four horizons in both products"),
        "percentile_monotonicity": report,
        "input": {"ensemble_cases": len(raw), "percentile_partitions": len(percentile_files),
                  "percentile_cases_after_policy": len(percentile), "initial_key_matches": initial_matches},
        "paired_sample": {"station_dates": station_dates, "cases": len(cases),
                          "stations": int(cases["station_id"].nunique()),
                          "initializations": int(cases["init_utc"].nunique()),
                          "first_observation_date": str(cases["observation_date"].min()),
                          "last_observation_date": str(cases["observation_date"].max())},
        "outputs": {name: output_record(path) for name, path in outputs.items()},
    })
    print(f"Paired comparison: {len(cases):,} cases, {station_dates:,} station-dates, "
          f"{cases['station_id'].nunique():,} stations", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_main(main))

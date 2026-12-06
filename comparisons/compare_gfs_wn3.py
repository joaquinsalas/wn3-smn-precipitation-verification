#!/usr/bin/env python3
"""Paired deterministic comparison of GFS with the WN3 point summaries.

Inputs: the GFS case partitions (``download_gfs.py extract``) and the paired
WN3 case table ``cases.csv.gz`` written by ``compare_ensemble_vs_percentiles.py``.
GFS is added only after an exact station/date/horizon join; observations and
initializations must agree and every station-date must keep all four
horizons, so the three forecast products share one sample.

Products compared as point forecasts: GFS, the WN3 ensemble mean and median
(member-wise totals) and the mean and median of the percentile sum. Measures:
bias, MAE, RMSE, MAE/RMSE skill relative to GFS and contingency scores for
thresholds of accumulated precipitation. Paired differences have
initialization-block bootstrap intervals.
"""

from __future__ import annotations

import argparse
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installation

from wn3smn.bootstrap import block_weights, percentile_interval  # noqa: E402
from wn3smn.cli import (  # noqa: E402
    DATA_ROOT, PAPER_ROOT, RESULTS_ROOT, nonnegative_float, positive_int, probability, run_main,
)
from wn3smn.constants import (  # noqa: E402
    BOOTSTRAP_REPLICATES, CASE_KEY_COLUMNS, CONFIDENCE_LEVEL, DEFAULT_YEAR, HORIZONS,
    MINIMUM_STATION_CASES, THRESHOLDS_MM,
)
from wn3smn.io import (  # noqa: E402
    atomic_json, atomic_to_csv, canonical_utc, case_files, normalize_case_keys, output_record,
    read_partitions, utc_now,
)
from wn3smn.latex import integer, macro_file, number, tabular, with_interval  # noqa: E402
from wn3smn.plotting import PRODUCT_COLORS, PRODUCT_MARKERS, plt, save_figure  # noqa: E402
from wn3smn.sample import strict_pair, verify_paired_observations  # noqa: E402
from wn3smn.scores import contingency_statistics, deterministic_statistics, skill  # noqa: E402

GENERATOR = "comparisons/compare_gfs_wn3.py"
PRODUCTS = OrderedDict((
    ("gfs", "gfs_mm"),
    ("wn3_raw_mean", "raw_mean_mm"),
    ("wn3_raw_median", "raw_p50_mm"),
    ("wn3_percentile_mean", "percentile_sum_mean_mm"),
    ("wn3_percentile_median", "percentile_sum_p50_mm"),
))
LABELS = {
    "gfs": "GFS",
    "wn3_raw_mean": "WN3 ensemble mean",
    "wn3_raw_median": "WN3 ensemble median",
    "wn3_percentile_mean": "WN3 percentile-sum mean",
    "wn3_percentile_median": "WN3 percentile-sum median",
}
CATEGORICAL = ("observed_event_frequency", "forecast_event_frequency", "frequency_bias", "pod", "far", "csi", "ets")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gfs-data-root", type=Path, default=DATA_ROOT / "gfs")
    parser.add_argument("--wn3-pair-cases", type=Path,
                        default=RESULTS_ROOT / "ensemble_vs_percentiles" / "cases.csv.gz")
    parser.add_argument("--output-root", type=Path, default=RESULTS_ROOT / "gfs_vs_wn3")
    parser.add_argument("--figure-output", type=Path, default=PAPER_ROOT / "figures")
    parser.add_argument("--latex-output", type=Path, default=PAPER_ROOT / "generated")
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR, help="Suffix of the figure names.")
    parser.add_argument("--minimum-cases", type=positive_int, default=MINIMUM_STATION_CASES)
    parser.add_argument("--bootstrap-replicates", type=positive_int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--confidence-level", type=probability, default=CONFIDENCE_LEVEL)
    parser.add_argument("--seed", type=int, default=20261116)
    parser.add_argument("--observation-tolerance-mm", type=nonnegative_float, default=1e-6)
    parser.add_argument("--dpi", type=positive_int, default=300)
    return parser.parse_args(argv)


def load_gfs(root: Path):
    columns = [*CASE_KEY_COLUMNS, "observation_mm", "init_utc", "gfs_mm", "gfs_grid_latitude",
               "gfs_grid_longitude", "gfs_grid_distance_km"]
    frame = read_partitions(case_files(root, "GFS"), usecols=columns)
    normalize_case_keys(frame, "GFS")
    frame["init_utc"] = canonical_utc(frame["init_utc"])
    values = frame[["observation_mm", "gfs_mm"]].to_numpy(float)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Invalid GFS or observed amounts")
    return frame


def load_wn3(path: Path):
    import pandas as pd

    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run compare_ensemble_vs_percentiles.py first")
    columns = [*CASE_KEY_COLUMNS, "observation_mm", "init_utc", "station_latitude", "station_longitude",
               *[column for column in PRODUCTS.values() if column != "gfs_mm"]]
    frame = pd.read_csv(path, usecols=columns, dtype={"station_id": str})
    normalize_case_keys(frame, "WN3 pairs")
    frame["init_utc"] = canonical_utc(frame["init_utc"])
    return frame


def match(gfs, wn3, tolerance: float):
    left, right, initial, station_dates = strict_pair(gfs, wn3)
    verify_paired_observations(left, right, tolerance, ("GFS", "WN3"))
    same_init = left["init_utc"].to_numpy() == right["init_utc"].to_numpy()
    if not same_init.all():
        index = int(np.flatnonzero(~same_init)[0])
        raise ValueError(f"Initialization mismatch at {left.loc[index, list(CASE_KEY_COLUMNS)].to_dict()}")
    cases = right.copy()
    for column in ("gfs_mm", "gfs_grid_latitude", "gfs_grid_longitude", "gfs_grid_distance_km"):
        cases[column] = left[column].to_numpy()
    observation = cases["observation_mm"].to_numpy(float)
    for product, column in PRODUCTS.items():
        error = cases[column].to_numpy(float) - observation
        cases[f"{product}_error_mm"] = error
        cases[f"{product}_absolute_error_mm"] = np.abs(error)
        cases[f"{product}_squared_error_mm2"] = error**2
    return cases, initial, station_dates


def with_skill(statistics: dict, reference: dict) -> dict:
    return {**statistics,
            "mae_difference_vs_gfs_mm": statistics["mae_mm"] - reference["mae_mm"],
            "rmse_difference_vs_gfs_mm": statistics["rmse_mm"] - reference["rmse_mm"],
            "mae_skill_vs_gfs": skill(statistics["mae_mm"], reference["mae_mm"]),
            "rmse_skill_vs_gfs": skill(statistics["rmse_mm"], reference["rmse_mm"])}


def deterministic_tables(cases, minimum_cases: int):
    import pandas as pd

    station_records = []
    for (station, horizon), group in cases.groupby(["station_id", "nominal_horizon_h"], sort=True):
        if len(group) < minimum_cases:
            continue
        observation = group["observation_mm"].to_numpy(float)
        stats = {p: deterministic_statistics(observation, group[c].to_numpy(float)) for p, c in PRODUCTS.items()}
        for product, values in stats.items():
            station_records.append({"station_id": station, "nominal_horizon_h": int(horizon), "product": product,
                                    **with_skill(values, stats["gfs"])})
    stations = pd.DataFrame(station_records)
    if stations.empty:
        raise ValueError("No station reaches --minimum-cases")
    records = []
    for horizon, group in cases.groupby("nominal_horizon_h", sort=True):
        observation = group["observation_mm"].to_numpy(float)
        stats = {p: deterministic_statistics(observation, group[c].to_numpy(float)) for p, c in PRODUCTS.items()}
        for product, values in stats.items():
            records.append({"aggregation": "micro_equal_case", "nominal_horizon_h": int(horizon), "product": product,
                            "n_stations": int(group["station_id"].nunique()), **with_skill(values, stats["gfs"])})
        subset = stations[stations["nominal_horizon_h"] == horizon]
        macro = {product: {name: float(table[name].mean()) for name in ("bias_mm", "mae_mm", "mse_mm2", "rmse_mm")}
                 for product, table in subset.groupby("product")}
        for product in PRODUCTS:
            table = subset[subset["product"] == product]
            records.append({"aggregation": "macro_equal_station", "nominal_horizon_h": int(horizon),
                            "product": product, "n_cases": int(table["n_cases"].sum()),
                            "n_stations": int(table["station_id"].nunique()),
                            **with_skill(macro[product], macro["gfs"])})
    return stations, pd.DataFrame(records)


def categorical_table(cases, minimum_cases: int):
    import pandas as pd

    records, station_records = [], []
    for horizon, group in cases.groupby("nominal_horizon_h", sort=True):
        observation = group["observation_mm"].to_numpy(float)
        for threshold in THRESHOLDS_MM:
            for product, column in PRODUCTS.items():
                records.append({"aggregation": "micro_equal_case", "nominal_horizon_h": int(horizon),
                                "product": product, "n_stations": int(group["station_id"].nunique()),
                                **contingency_statistics(observation, group[column].to_numpy(float), threshold)})
    for (station, horizon), group in cases.groupby(["station_id", "nominal_horizon_h"], sort=True):
        if len(group) < minimum_cases:
            continue
        observation = group["observation_mm"].to_numpy(float)
        for threshold in THRESHOLDS_MM:
            for product, column in PRODUCTS.items():
                station_records.append({"station_id": station, "nominal_horizon_h": int(horizon), "product": product,
                                        **contingency_statistics(observation, group[column].to_numpy(float), threshold)})
    stations = pd.DataFrame(station_records)
    for (horizon, threshold, product), group in stations.groupby(["nominal_horizon_h", "threshold_mm", "product"]):
        records.append({"aggregation": "macro_equal_station", "nominal_horizon_h": int(horizon),
                        "threshold_mm": float(threshold), "product": product,
                        "n_cases": int(group["n_cases"].sum()), "n_stations": int(group["station_id"].nunique()),
                        **{name: int(group[name].sum()) for name in ("hits", "misses", "false_alarms", "correct_negatives")},
                        **{name: float(group[name].mean(skipna=True)) for name in CATEGORICAL}})
    return pd.DataFrame(records)


def bootstrap(cases, replicates: int, level: float, seed: int):
    """Initialization-block intervals for MAE/RMSE differences and skill vs GFS."""
    import pandas as pd

    blocks = sorted(cases["init_utc"].unique())
    weights = block_weights(len(blocks), replicates, seed)
    records = []
    for horizon, group in cases.groupby("nominal_horizon_h", sort=True):
        columns = ["count"] + [f"{p}_{kind}" for p in PRODUCTS for kind in ("absolute_error_mm", "squared_error_mm2")]
        work = group.assign(count=1.0)
        sums = work.groupby("init_utc")[columns].sum().reindex(blocks, fill_value=0.0).to_numpy(float)
        totals = weights @ sums
        point = sums.sum(axis=0)
        n_boot, n_point = totals[:, 0], point[0]

        def values(array, n, product):
            index = columns.index(f"{product}_absolute_error_mm")
            mae = array[..., index] / n
            rmse = np.sqrt(array[..., index + 1] / n)
            return mae, rmse

        gfs_mae_b, gfs_rmse_b = values(totals, n_boot, "gfs")
        gfs_mae, gfs_rmse = values(point, n_point, "gfs")
        for product in list(PRODUCTS)[1:]:
            mae_b, rmse_b = values(totals, n_boot, product)
            mae, rmse = values(point, n_point, product)
            estimates = {
                "mae_difference_mm": (mae - gfs_mae, mae_b - gfs_mae_b),
                "rmse_difference_mm": (rmse - gfs_rmse, rmse_b - gfs_rmse_b),
                "mae_skill_vs_gfs": (1 - mae / gfs_mae, 1 - mae_b / gfs_mae_b),
                "rmse_skill_vs_gfs": (1 - rmse / gfs_rmse, 1 - rmse_b / gfs_rmse_b),
            }
            for metric, (estimate, replicate_values) in estimates.items():
                lower, upper = percentile_interval(replicate_values, level)
                records.append({"aggregation": "micro_equal_case", "nominal_horizon_h": int(horizon),
                                "product": product, "metric": metric, "point_estimate": float(estimate),
                                "ci_lower": lower, "ci_upper": upper, "confidence_level": level,
                                "bootstrap_replicates": replicates, "n_initialization_blocks": len(blocks),
                                "seed": seed})
    return pd.DataFrame(records)


def write_latex(cases, global_table, intervals, output: Path) -> list[Path]:
    paths = [macro_file(output / "report_values_gfs.tex", GENERATOR, [
        ("GFSPairedCases", integer(len(cases))),
        ("GFSPairedStationDates", integer(len(cases) // len(HORIZONS))),
        ("GFSPairedStations", integer(cases["station_id"].nunique())),
        ("GFSPairedInitializations", integer(cases["init_utc"].nunique())),
        ("GFSPairedFirstDate", cases["observation_date"].min()),
        ("GFSPairedLastDate", cases["observation_date"].max()),
        ("GFSMedianGridDistanceKm", number(cases.drop_duplicates("station_id")["gfs_grid_distance_km"].median(), 1)),
        ("GFSMaximumGridDistanceKm", number(cases["gfs_grid_distance_km"].max(), 1)),
    ])]
    micro = global_table[global_table["aggregation"] == "micro_equal_case"]
    gfs = micro[micro["product"] == "gfs"].sort_values("nominal_horizon_h")
    paths.append(tabular(output / "table_gfs_global.tex", GENERATOR, "rrrrr",
                         [r"Lead (h) & Cases & Bias (mm) & MAE (mm) & RMSE (mm) \\"],
                         [f"{int(r.nominal_horizon_h)} & {integer(r.n_cases)} & {number(r.bias_mm)} & "
                          f"{number(r.mae_mm)} & {number(r.rmse_mm)} \\\\" for r in gfs.itertuples(index=False)]))
    body = []
    for position, horizon in enumerate(HORIZONS):
        local = micro[micro["nominal_horizon_h"] == horizon].set_index("product")
        for index, product in enumerate(PRODUCTS):
            row = local.loc[product]
            lead = rf"\multirow{{{len(PRODUCTS)}}}{{*}}{{{horizon}}}" if index == 0 else ""
            body.append(f"{lead} & {LABELS[product]} & {number(row.bias_mm)} & {number(row.mae_mm)} & "
                        f"{number(row.rmse_mm)} & {number(row.mae_skill_vs_gfs)} \\\\")
        if position < len(HORIZONS) - 1:
            body.append(r"\addlinespace")
    paths.append(tabular(output / "table_gfs_vs_wn3.tex", GENERATOR, "rlrrrr",
                         [r"Lead & Product & Bias & MAE & RMSE & MAE skill \\",
                          r"(h) & & (mm) & (mm) & (mm) & vs.\ GFS \\"], body))
    mae = intervals[intervals["metric"] == "mae_difference_mm"].set_index(["nominal_horizon_h", "product"])
    rmse = intervals[intervals["metric"] == "rmse_difference_mm"].set_index(["nominal_horizon_h", "product"])
    body = []
    products = list(PRODUCTS)[1:]
    for position, horizon in enumerate(HORIZONS):
        for index, product in enumerate(products):
            a, b = mae.loc[(horizon, product)], rmse.loc[(horizon, product)]
            lead = rf"\multirow{{{len(products)}}}{{*}}{{{horizon}}}" if index == 0 else ""
            body.append(f"{lead} & {LABELS[product]} & {with_interval(a.point_estimate, a.ci_lower, a.ci_upper)} & "
                        f"{with_interval(b.point_estimate, b.ci_lower, b.ci_upper)} \\\\")
        if position < len(HORIZONS) - 1:
            body.append(r"\addlinespace")
    paths.append(tabular(output / "table_gfs_bootstrap_ci.tex", GENERATOR, "rlrr",
                         [r"Lead (h) & WN3 product & $\Delta$MAE [CI] & $\Delta$RMSE [CI] \\"], body))
    return paths


def figures(global_table, categorical, output: Path, year: int, dpi: int) -> list[Path]:
    micro = global_table[global_table["aggregation"] == "micro_equal_case"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharex=True)
    for product in PRODUCTS:
        table = micro[micro["product"] == product].sort_values("nominal_horizon_h")
        for axis, metric, title in zip(axes, ("bias_mm", "mae_mm", "rmse_mm"),
                                       ("Bias", "Mean absolute error", "Root-mean-square error")):
            axis.plot(table["nominal_horizon_h"], table[metric], marker=PRODUCT_MARKERS[product],
                      color=PRODUCT_COLORS[product], linewidth=1.8, markersize=5, label=LABELS[product])
            axis.set(title=title, xlabel="Accumulation horizon (h)", ylabel="mm")
            axis.grid(alpha=0.25)
            axis.set_xticks(HORIZONS)
    axes[0].axhline(0.0, color="0.6", linewidth=0.8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(bottom=0.25, top=0.9, wspace=0.28)
    paths = save_figure(fig, output, f"gfs_vs_wn3_by_horizon_{year}", dpi)

    table = categorical[categorical["aggregation"] == "micro_equal_case"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.8), sharex=True, sharey=True)
    for axis, horizon in zip(axes.flat, HORIZONS):
        local = table[table["nominal_horizon_h"] == horizon]
        for product in PRODUCTS:
            data = local[local["product"] == product].sort_values("threshold_mm")
            axis.plot(data["threshold_mm"], data["csi"], marker="o", linewidth=1.6, markersize=4,
                      color=PRODUCT_COLORS[product], label=LABELS[product])
        axis.set_xscale("log")
        axis.set_xticks(THRESHOLDS_MM)
        axis.set_xticklabels([f"{value:g}" for value in THRESHOLDS_MM])
        axis.set_ylim(-0.02, 1.02)
        axis.set_title(f"{horizon} h")
        axis.grid(alpha=0.25, which="both")
    for axis in axes[-1, :]:
        axis.set_xlabel("Accumulated-precipitation threshold (mm)")
    for axis in axes[:, 0]:
        axis.set_ylabel("Critical success index")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(bottom=0.17, top=0.95, hspace=0.24, wspace=0.18)
    return paths + save_figure(fig, output, f"gfs_threshold_performance_{year}", dpi)


def main(argv=None) -> int:
    args = parse_args(argv)
    gfs = load_gfs(args.gfs_data_root)
    wn3 = load_wn3(args.wn3_pair_cases)
    cases, initial, station_dates = match(gfs, wn3, args.observation_tolerance_mm)
    stations, global_table = deterministic_tables(cases, args.minimum_cases)
    categorical = categorical_table(cases, args.minimum_cases)
    intervals = bootstrap(cases, args.bootstrap_replicates, args.confidence_level, args.seed)

    out = args.output_root
    outputs = {
        "cases": atomic_to_csv(cases, out / "cases.csv.gz", compression="gzip"),
        "global": atomic_to_csv(global_table, out / "global_comparison.csv"),
        "stations": atomic_to_csv(stations, out / "station_comparison.csv"),
        "categorical": atomic_to_csv(categorical, out / "categorical_comparison.csv"),
        "bootstrap": atomic_to_csv(intervals, out / "bootstrap_intervals.csv"),
    }
    for path in write_latex(cases, global_table, intervals, args.latex_output) + \
            figures(global_table, categorical, args.figure_output, args.year, args.dpi):
        outputs[path.name] = path
    atomic_json(out / "manifest.json", {
        "created_utc": utc_now(),
        "products": {product: {"label": LABELS[product], "column": column} for product, column in PRODUCTS.items()},
        "matching_policy": ("one-to-one join by station, date and horizon; observations and initializations "
                            "agree; station-dates present at 24, 48, 72 and 96 h in all three products"),
        "metric_policy": "point-forecast measures only; probabilistic comparisons in supplementary_analysis.py",
        "bootstrap": {"unit": "init_utc", "replicates": args.bootstrap_replicates,
                      "confidence_level": args.confidence_level, "seed": args.seed},
        "input": {"gfs_cases": len(gfs), "wn3_pair_cases": len(wn3), "initial_key_matches": initial},
        "paired_sample": {"station_dates": station_dates, "cases": len(cases),
                          "stations": int(cases["station_id"].nunique()),
                          "initializations": int(cases["init_utc"].nunique()),
                          "first_observation_date": str(cases["observation_date"].min()),
                          "last_observation_date": str(cases["observation_date"].max())},
        "outputs": {name: output_record(path) for name, path in outputs.items()},
    })
    print(global_table[global_table["aggregation"] == "micro_equal_case"].to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_main(main))

#!/usr/bin/env python3
"""Figures and LaTeX fragments for the accumulated 64-member WN3 ensemble.

Reads the products of ``score_wn3_ensemble.py`` and writes (PNG and PDF):

* ``raw_global_performance_by_horizon_<year>``  WIS/CRPS, ensemble-mean error, coverage
* ``raw_spread_skill_by_horizon_<year>``         RMS spread, RMSE and their ratio
* ``raw_brier_by_threshold_<year>``              fair and empirical Brier scores
* ``raw_reliability_diagrams_<year>``            reliability for 1, 10 and 25 mm
* ``raw_rank_histograms_<year>``                 randomized 65-bin rank histograms
* ``raw_station_error_maps_<year>``              station fair CRPS, bias, coverage (cartopy)

and the fragments ``report_values_raw.tex``, ``table_raw_global.tex`` and
``table_raw_brier.tex``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installation

from wn3smn.cli import DEFAULT_KMZ, PAPER_ROOT, RESULTS_ROOT, positive_int, run_main  # noqa: E402
from wn3smn.constants import DEFAULT_YEAR, ENSEMBLE_MEMBERS, HORIZONS  # noqa: E402
from wn3smn.io import atomic_json  # noqa: E402
from wn3smn.latex import integer, macro_file, number, tabular  # noqa: E402
from wn3smn.plotting import add_map_context, colour_limits, plt, require_cartopy, save_figure  # noqa: E402
from wn3smn.smn import read_kmz_catalogue  # noqa: E402

GENERATOR = "comparisons/figures_wn3_ensemble.py"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT / "wn3_ensemble")
    parser.add_argument("--figure-output", type=Path, default=PAPER_ROOT / "figures")
    parser.add_argument("--latex-output", type=Path, default=PAPER_ROOT / "generated")
    parser.add_argument("--kmz", type=Path, default=DEFAULT_KMZ)
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR, help="Suffix of the figure names.")
    parser.add_argument("--reliability-thresholds", default="1,10,25")
    parser.add_argument("--dpi", type=positive_int, default=300)
    parser.add_argument("--skip-maps", action="store_true", help="Do not draw cartopy station maps.")
    return parser.parse_args(argv)


def load(root: Path) -> dict:
    import pandas as pd

    names = {"global": "global_metrics.csv", "station": "station_metrics.csv", "brier": "brier_by_threshold.csv",
             "reliability": "reliability.csv", "ranks": "rank_histogram.csv"}
    products = {}
    for key, name in names.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run score_wn3_ensemble.py first")
        products[key] = pd.read_csv(path, dtype={"station_id": str})
        if set(products[key]["nominal_horizon_h"].astype(int)) != set(HORIZONS):
            raise ValueError(f"{name} does not contain the four horizons")
    products["manifest"] = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    return products


def micro(global_metrics):
    return global_metrics[global_metrics["aggregation"] == "micro_equal_case"].sort_values("nominal_horizon_h")


def performance(global_metrics, output, year, dpi):
    m = micro(global_metrics)
    x = m["nominal_horizon_h"].to_numpy(int)
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.35), constrained_layout=True)
    axes[0].plot(x, m["wis_mm"], marker="o", label="WIS")
    axes[0].plot(x, m["fair_crps_mm"], marker="s", label="Fair CRPS")
    axes[0].plot(x, m["crps_mm"], marker="^", label="Empirical CRPS", alpha=0.75)
    axes[0].set(title="Probabilistic accuracy", ylabel="Score (mm; lower is better)")
    axes[1].plot(x, m["mean_mae_mm"], marker="o", label="MAE")
    axes[1].plot(x, m["mean_rmse_mm"], marker="s", label="RMSE")
    axes[1].set(title="Ensemble-mean error", ylabel="Error (mm; lower is better)")
    axes[2].plot(x, m["central_50_coverage"], marker="o", label="Central 50%")
    axes[2].plot(x, m["central_80_coverage"], marker="s", label="Central 80%")
    axes[2].axhline(0.5, color="C0", linestyle="--", alpha=0.55)
    axes[2].axhline(0.8, color="C1", linestyle="--", alpha=0.55)
    axes[2].set(title="Interval calibration (strict)", ylabel="Empirical coverage", ylim=(0, 1))
    for axis in axes:
        axis.set_xticks(HORIZONS)
        axis.set_xlabel("Accumulation horizon (h)")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    return save_figure(fig, output, f"raw_global_performance_by_horizon_{year}", dpi)


def spread_skill(global_metrics, output, year, dpi):
    m = micro(global_metrics)
    x = m["nominal_horizon_h"].to_numpy(int)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.35), constrained_layout=True)
    axes[0].plot(x, m["ensemble_rms_spread_mm"], marker="o", label="RMS spread")
    axes[0].plot(x, m["mean_rmse_mm"], marker="s", label="Ensemble-mean RMSE")
    axes[0].set(title="Spread and forecast error", ylabel="Precipitation (mm)")
    axes[0].legend(fontsize=8)
    axes[1].plot(x, m["spread_skill_ratio"], marker="o", color="#8e24aa", label="RMS spread / RMSE")
    axes[1].axhline(1, color="#333333", linestyle="--", label="Ideal ratio")
    axes[1].set(title="Spread-skill ratio", ylabel="RMS spread / RMSE", ylim=(0, 1.2))
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.set_xticks(HORIZONS)
        axis.set_xlabel("Accumulation horizon (h)")
        axis.grid(alpha=0.25)
    return save_figure(fig, output, f"raw_spread_skill_by_horizon_{year}", dpi)


def brier(table, output, year, dpi):
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), constrained_layout=True)
    for axis, field, title in zip(axes, ("fair_brier_score", "brier_score"), ("Fair Brier score", "Empirical Brier score")):
        for horizon in HORIZONS:
            subset = table[table["nominal_horizon_h"] == horizon].sort_values("threshold_mm")
            axis.plot(subset["threshold_mm"], subset[field], marker="o", label=f"{horizon} h")
        axis.set_xscale("log")
        axis.set_xticks(sorted(table["threshold_mm"].unique()))
        axis.set_xticklabels([f"{value:g}" for value in sorted(table["threshold_mm"].unique())])
        axis.set(xlabel="Accumulated-precipitation threshold (mm)", ylabel="Brier score (lower is better)", title=title)
        axis.grid(alpha=0.25, which="both")
        axis.legend(fontsize=8)
    return save_figure(fig, output, f"raw_brier_by_threshold_{year}", dpi)


def reliability(table, thresholds, output, year, dpi):
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 9.0), constrained_layout=True)
    for axis, horizon in zip(axes.flat, HORIZONS):
        axis.plot([0, 1], [0, 1], color="#555555", linestyle="--", label="Perfect")
        for threshold in thresholds:
            subset = table[(table["nominal_horizon_h"] == horizon)
                           & np.isclose(table["threshold_mm"], threshold)].sort_values("mean_forecast_probability")
            if subset.empty:
                continue
            x, y = subset["mean_forecast_probability"].to_numpy(float), subset["observed_relative_frequency"].to_numpy(float)
            counts = subset["n_cases"].to_numpy(float)
            line, = axis.plot(x, y, linewidth=1.3, label=f"{threshold:g} mm")
            axis.scatter(x, y, s=18 + 82 * np.sqrt(counts / counts.max()), color=line.get_color(), alpha=0.75,
                         edgecolors="white", linewidths=0.4)
        axis.set(xlim=(0, 1), ylim=(0, 1), title=f"{horizon} h", xlabel="Mean forecast probability",
                 ylabel="Observed relative frequency")
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8, loc="upper left")
        axis.text(0.98, 0.02, r"marker area $\propto$ cases", ha="right", va="bottom",
                  transform=axis.transAxes, fontsize=7, color="#555555")
    return save_figure(fig, output, f"raw_reliability_diagrams_{year}", dpi)


def ranks(table, output, year, dpi):
    bins = ENSEMBLE_MEMBERS + 1
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), constrained_layout=True)
    for axis, horizon in zip(axes.flat, HORIZONS):
        subset = table[table["nominal_horizon_h"] == horizon].sort_values("rank")
        if not np.array_equal(subset["rank"].to_numpy(int), np.arange(bins)):
            raise ValueError(f"The rank histogram needs ranks 0..{ENSEMBLE_MEMBERS} at {horizon} h")
        axis.bar(subset["rank"], subset["relative_frequency"], width=0.9, color="#1976d2", alpha=0.85)
        axis.axhline(1 / bins, color="#d62728", linestyle="--", label=f"Uniform: 1/{bins}")
        axis.set(xlim=(-1, bins), title=f"{horizon} h", xlabel=f"Observation rank (0-{ENSEMBLE_MEMBERS})",
                 ylabel="Relative frequency")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(fontsize=8)
    return save_figure(fig, output, f"raw_rank_histograms_{year}", dpi)


def station_maps(stations, kmz, output, year, dpi):
    import pandas as pd

    ccrs, _ = require_cartopy()
    catalogue = pd.DataFrame([{"station_id": s.station_id, "latitude": s.latitude, "longitude": s.longitude}
                              for s in read_kmz_catalogue(kmz)])
    merged = stations.merge(catalogue, on="station_id", how="inner", validate="many_to_one")
    panels = (("fair_crps_mm", "Fair CRPS (mm)", "viridis", "positive"),
              ("mean_bias_mm", "Ensemble-mean bias (mm)", "RdBu_r", "symmetric"),
              ("central_80_coverage", "Central-80% coverage (strict)", "plasma", "unit"))
    fig, axes = plt.subplots(4, 3, figsize=(14.2, 15.8), subplot_kw={"projection": ccrs.PlateCarree()},
                             constrained_layout=True)
    for row, horizon in enumerate(HORIZONS):
        subset = merged[merged["nominal_horizon_h"] == horizon]
        for column, (field, label, cmap, kind) in enumerate(panels):
            axis = axes[row, column]
            transform = add_map_context(axis)
            vmin, vmax = colour_limits(subset[field], kind)
            artist = axis.scatter(subset["longitude"], subset["latitude"], c=subset[field], s=7, cmap=cmap,
                                  vmin=vmin, vmax=vmax, linewidths=0, transform=transform)
            axis.set_title(f"{horizon} h - {label}", fontsize=9)
            fig.colorbar(artist, ax=axis, orientation="horizontal", pad=0.035, shrink=0.78)
    return save_figure(fig, output, f"raw_station_error_maps_{year}", dpi)


def latex(products, output: Path) -> list[Path]:
    m = micro(products["global"])
    macro = products["global"][products["global"]["aggregation"] == "macro_equal_station"]
    sample = products["manifest"]["sample"]
    paths = [macro_file(output / "report_values_raw.tex", GENERATOR, [
        ("RawCommonCases", integer(sample["station_dates"])),
        ("RawTotalCases", integer(sample["cases"])),
        ("RawEvaluatedStations", integer(sample["stations"])),
        ("RawMacroStations", integer(macro["n_stations"].min())),
        ("RawEvaluationStart", sample["first_observation_date"]),
        ("RawEvaluationEnd", sample["last_observation_date"]),
        ("RawInitializations", integer(sample["initializations"])),
        ("RawMembers", ENSEMBLE_MEMBERS),
    ])]
    body = [f"{int(r.nominal_horizon_h)} & {number(r.wis_mm)} & {number(r.fair_crps_mm)} & {number(r.mean_bias_mm)} & "
            f"{number(r.mean_mae_mm)} & {number(r.mean_rmse_mm)} & {number(r.central_50_coverage)} & "
            f"{number(r.central_80_coverage)} & {number(r.spread_skill_ratio)} \\\\" for r in m.itertuples(index=False)]
    paths.append(tabular(output / "table_raw_global.tex", GENERATOR, "rrrrrrrrr",
                         [r"$H$ (h) & WIS & fair CRPS & bias & MAE & RMSE & cov.\ 50\% & cov.\ 80\% & spread/RMSE \\"],
                         body))
    pivot = products["brier"].pivot(index="threshold_mm", columns="nominal_horizon_h", values="fair_brier_score")
    body = [f"{float(threshold):g} & " + " & ".join(number(row[h], 4) for h in HORIZONS) + r" \\"
            for threshold, row in pivot.sort_index().iterrows()]
    paths.append(tabular(output / "table_raw_brier.tex", GENERATOR, "rrrrr",
                         [r"Threshold (mm) & 24 h & 48 h & 72 h & 96 h \\"], body))
    return paths


def main(argv=None) -> int:
    args = parse_args(argv)
    thresholds = [float(value) for value in args.reliability_thresholds.split(",") if value.strip()]
    products = load(args.results_root)
    out = args.figure_output
    written = []
    written += performance(products["global"], out, args.year, args.dpi)
    written += spread_skill(products["global"], out, args.year, args.dpi)
    written += brier(products["brier"], out, args.year, args.dpi)
    written += reliability(products["reliability"], thresholds, out, args.year, args.dpi)
    written += ranks(products["ranks"], out, args.year, args.dpi)
    if not args.skip_maps:
        written += station_maps(products["station"], args.kmz, out, args.year, args.dpi)
    written += latex(products, args.latex_output)
    atomic_json(args.results_root / "figures_manifest.json",
                {"generated": [str(path.resolve()) for path in written], "maps": not args.skip_maps})
    print("\n".join(str(path) for path in written), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_main(main))

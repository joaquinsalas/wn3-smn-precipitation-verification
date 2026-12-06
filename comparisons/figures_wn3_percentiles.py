#!/usr/bin/env python3
"""Figures and LaTeX fragments for the Earth Engine percentile-sum product.

Reads the products of ``score_wn3_percentiles.py`` and writes (PNG and PDF):

* ``global_performance_by_horizon_<year>`` and its three panels
  ``global_wis_by_horizon_<year>``, ``global_deterministic_error_by_horizon_<year>``,
  ``global_interval_coverage_by_horizon_<year>``;
* ``station_error_maps_<year>`` (WIS, bias of the summed mean, strict central-80%
  coverage by horizon) and one map per metric and horizon (cartopy);

and the fragments ``table_percentile_global.tex`` (micro and macro averages)
and ``report_values_percentile.tex``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installation

from wn3smn.cli import DEFAULT_KMZ, PAPER_ROOT, RESULTS_ROOT, positive_int, run_main  # noqa: E402
from wn3smn.constants import DEFAULT_YEAR, HORIZONS  # noqa: E402
from wn3smn.io import atomic_json  # noqa: E402
from wn3smn.latex import integer, macro_file, number, tabular  # noqa: E402
from wn3smn.plotting import add_map_context, colour_limits, plt, require_cartopy, save_figure  # noqa: E402
from wn3smn.smn import read_kmz_catalogue  # noqa: E402

GENERATOR = "comparisons/figures_wn3_percentiles.py"
MAP_PANELS = (("wis_mm", "WIS (mm)", "viridis", "positive"),
              ("mean_bias_mm", "Bias of the summed mean (mm)", "RdBu_r", "symmetric"),
              ("central_80_coverage", "Central-80% coverage (strict)", "plasma", "unit"))


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT / "wn3_percentiles")
    parser.add_argument("--figure-output", type=Path, default=PAPER_ROOT / "figures")
    parser.add_argument("--latex-output", type=Path, default=PAPER_ROOT / "generated")
    parser.add_argument("--kmz", type=Path, default=DEFAULT_KMZ)
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR, help="Suffix of the figure names.")
    parser.add_argument("--dpi", type=positive_int, default=300)
    parser.add_argument("--skip-maps", action="store_true")
    return parser.parse_args(argv)


def performance(global_metrics, output, year, dpi):
    m = global_metrics[global_metrics["aggregation"] == "micro_equal_case"].sort_values("nominal_horizon_h")
    x = m["nominal_horizon_h"]
    panels = [
        ("global_wis_by_horizon", "Weighted interval score", "WIS (mm)", [(m["wis_mm"], "WIS", "o")]),
        ("global_deterministic_error_by_horizon", "Error of the summed mean", "Error (mm)",
         [(m["mean_mae_mm"], "MAE", "o"), (m["mean_rmse_mm"], "RMSE", "s")]),
        ("global_interval_coverage_by_horizon", "Interval coverage (strict)", "Empirical coverage",
         [(m["central_50_coverage"], "Central 50%", "o"), (m["central_80_coverage"], "Central 80%", "s")]),
    ]
    written = []
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), constrained_layout=True)
    for axis, (_, title, ylabel, series) in zip(axes, panels):
        for values, label, marker in series:
            axis.plot(x, values, marker=marker, label=label)
        if "coverage" in ylabel.lower():
            axis.axhline(0.5, color="C0", linestyle="--", alpha=0.5)
            axis.axhline(0.8, color="C1", linestyle="--", alpha=0.5)
            axis.set_ylim(0, 1)
        axis.set(xticks=HORIZONS, xlabel="Accumulation horizon (h)", ylabel=ylabel, title=title)
        axis.grid(alpha=0.25)
        if len(series) > 1:
            axis.legend(fontsize=8)
    written += save_figure(fig, output, f"global_performance_by_horizon_{year}", dpi)
    for stem, title, ylabel, series in panels:
        fig, axis = plt.subplots(figsize=(6.5, 4.8), constrained_layout=True)
        for values, label, marker in series:
            axis.plot(x, values, marker=marker, label=label)
        if "coverage" in stem:
            axis.axhline(0.5, color="C0", linestyle="--", alpha=0.5)
            axis.axhline(0.8, color="C1", linestyle="--", alpha=0.5)
            axis.set_ylim(0, 1)
        axis.set(xticks=HORIZONS, xlabel="Accumulation horizon (h)", ylabel=ylabel, title=title)
        axis.grid(alpha=0.25)
        if len(series) > 1:
            axis.legend()
        written += save_figure(fig, output, f"{stem}_{year}", dpi)
    return written


def maps(stations, kmz, output, year, dpi):
    import pandas as pd

    ccrs, _ = require_cartopy()
    catalogue = pd.DataFrame([{"station_id": s.station_id, "latitude": s.latitude, "longitude": s.longitude}
                              for s in read_kmz_catalogue(kmz)])
    merged = stations.merge(catalogue, on="station_id", how="inner", validate="many_to_one")
    written = []
    fig, axes = plt.subplots(4, 3, figsize=(14.2, 15.8), subplot_kw={"projection": ccrs.PlateCarree()},
                             constrained_layout=True)
    for row, horizon in enumerate(HORIZONS):
        subset = merged[merged["nominal_horizon_h"] == horizon]
        for column, (field, label, cmap, kind) in enumerate(MAP_PANELS):
            axis = axes[row, column]
            transform = add_map_context(axis)
            vmin, vmax = colour_limits(subset[field], kind)
            artist = axis.scatter(subset["longitude"], subset["latitude"], c=subset[field], s=7, cmap=cmap,
                                  vmin=vmin, vmax=vmax, linewidths=0, transform=transform)
            axis.set_title(f"{horizon} h - {label}", fontsize=9)
            fig.colorbar(artist, ax=axis, orientation="horizontal", pad=0.035, shrink=0.78)
    written += save_figure(fig, output, f"station_error_maps_{year}", dpi)
    for horizon in HORIZONS:
        subset = merged[merged["nominal_horizon_h"] == horizon]
        for field, label, cmap, kind in MAP_PANELS:
            fig, axis = plt.subplots(figsize=(7.0, 5.8), subplot_kw={"projection": ccrs.PlateCarree()},
                                     constrained_layout=True)
            transform = add_map_context(axis)
            vmin, vmax = colour_limits(subset[field], kind)
            artist = axis.scatter(subset["longitude"], subset["latitude"], c=subset[field], s=8, cmap=cmap,
                                  vmin=vmin, vmax=vmax, linewidths=0, transform=transform)
            axis.set_title(f"{horizon} h - {label}", fontsize=10)
            fig.colorbar(artist, ax=axis, orientation="horizontal", pad=0.04, shrink=0.8)
            written += save_figure(fig, output, f"station_error_{field}_{horizon:03d}h_{year}", dpi)
    return written


def latex(global_metrics, stations, manifest, output: Path) -> list[Path]:
    body = []
    for aggregation, label in (("micro_equal_case", "Micro"), ("macro_equal_station", "Macro")):
        table = global_metrics[global_metrics["aggregation"] == aggregation].sort_values("nominal_horizon_h")
        for index, row in enumerate(table.itertuples(index=False)):
            lead = rf"\multirow{{{len(table)}}}{{*}}{{{label}}}" if index == 0 else ""
            body.append(f"{lead} & {int(row.nominal_horizon_h)} & {number(row.wis_mm)} & {number(row.mean_bias_mm)} & "
                        f"{number(row.mean_mae_mm)} & {number(row.mean_rmse_mm)} & "
                        f"{number(row.central_50_coverage)} & {number(row.central_80_coverage)} \\\\")
        if aggregation == "micro_equal_case":
            body.append(r"\midrule")
    paths = [tabular(output / "table_percentile_global.tex", GENERATOR, "@{}ccrrrrrr@{}",
                     [r"Aggregation & Horizon (h) & WIS & Mean bias & Mean MAE & Mean RMSE & Cov.\ 50\% & Cov.\ 80\% \\"],
                     body)]
    micro = global_metrics[global_metrics["aggregation"] == "micro_equal_case"]
    macro = global_metrics[global_metrics["aggregation"] == "macro_equal_station"]
    paths.append(macro_file(output / "report_values_percentile.tex", GENERATOR, [
        ("PercentileCommonCases", integer(micro["n_cases"].iloc[0])),
        ("PercentileStations", integer(micro["n_stations"].iloc[0])),
        ("PercentileMacroCases", integer(macro["n_cases"].min())),
        ("PercentileMacroStations", integer(macro["n_stations"].min())),
        ("PercentileInitializations", integer(manifest["sample"]["initializations"])),
    ]))
    return paths


def main(argv=None) -> int:
    import pandas as pd

    args = parse_args(argv)
    global_path, station_path = args.results_root / "global_metrics.csv", args.results_root / "station_metrics.csv"
    for path in (global_path, station_path):
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run score_wn3_percentiles.py first")
    global_metrics = pd.read_csv(global_path)
    stations = pd.read_csv(station_path, dtype={"station_id": str})
    manifest = json.loads((args.results_root / "manifest.json").read_text(encoding="utf-8"))
    written = performance(global_metrics, args.figure_output, args.year, args.dpi)
    if not args.skip_maps:
        written += maps(stations, args.kmz, args.figure_output, args.year, args.dpi)
    written += latex(global_metrics, stations, manifest, args.latex_output)
    atomic_json(args.results_root / "figures_manifest.json",
                {"generated": [str(path.resolve()) for path in written], "maps": not args.skip_maps})
    print("\n".join(str(path) for path in written), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_main(main))

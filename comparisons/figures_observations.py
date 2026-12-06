#!/usr/bin/env python3
"""Figures describing the SMN observational sample.

* ``station_locations_catalogue_<year>``  stations in the official KMZ catalogue
* ``station_locations_selected_<year>``   stations with at least one valid PRECIP value
                                          (optionally marking the paired-sample stations)
* ``grafica_disponibilidad_estaciones_<year>_fondo_blanco`` and
  ``grafica_disponibilidad_estaciones_<year>``  day-by-station availability matrix
  (white and dark backgrounds)
* ``monthly_observed_precipitation_<year>``  median monthly station total, IQR and
  number of station-months with at least 80% of daily values

Also writes ``availability_matrix_<year>.csv``, ``stations_with_precipitation_<year>.csv``,
``monthly_observed_precipitation_<year>.csv`` and ``report_values_observations.tex``.
"""

from __future__ import annotations

import argparse
import math
import sys
from calendar import monthrange
from datetime import date, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installation

from wn3smn.cli import (  # noqa: E402
    DEFAULT_KMZ, DEFAULT_SMN_ROOT, PAPER_ROOT, RESULTS_ROOT, positive_int, probability, run_main,
)
from wn3smn.constants import DEFAULT_YEAR  # noqa: E402
from wn3smn.io import atomic_to_csv  # noqa: E402
from wn3smn.latex import integer, macro_file  # noqa: E402
from wn3smn.plotting import add_map_context, plt, require_cartopy, save_figure  # noqa: E402
from wn3smn.smn import parse_daily_file, read_kmz_catalogue, station_files  # noqa: E402

GENERATOR = "comparisons/figures_observations.py"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def parse_date(value: str) -> date:
    return date.fromisoformat(value)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smn-root", type=Path, default=DEFAULT_SMN_ROOT)
    parser.add_argument("--kmz", type=Path, default=DEFAULT_KMZ)
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR)
    parser.add_argument("--end-date", type=parse_date, default=None,
                        help="Last day shown in the availability matrix (default: 31 December).")
    parser.add_argument("--paired-stations", type=Path,
                        default=RESULTS_ROOT / "gfs_vs_wn3" / "cases.csv.gz",
                        help="Optional case table whose stations are marked on the selection map.")
    parser.add_argument("--output-root", type=Path, default=RESULTS_ROOT / "observations")
    parser.add_argument("--figure-output", type=Path, default=PAPER_ROOT / "figures")
    parser.add_argument("--latex-output", type=Path, default=PAPER_ROOT / "generated")
    parser.add_argument("--monthly-min-coverage", type=probability, default=0.80)
    parser.add_argument("--dpi", type=positive_int, default=300)
    parser.add_argument("--availability-dpi", type=positive_int, default=180)
    parser.add_argument("--skip-maps", action="store_true")
    return parser.parse_args(argv)


def read_observations(smn_root: Path, catalogue_ids: set[str], year: int):
    import pandas as pd

    rows = []
    files = list(station_files(smn_root))
    if not files:
        raise FileNotFoundError(f"No dia*.txt files below {smn_root}")
    seen = set()
    for number, (station_id, path) in enumerate(files, start=1):
        if station_id in seen:
            continue
        seen.add(station_id)
        rows += [(station_id, day, value) for day, value in parse_daily_file(path).items() if day.year == year]
        if number % 500 == 0 or number == len(files):
            print(f"SMN files parsed: {number}/{len(files)}", flush=True)
    frame = pd.DataFrame(rows, columns=["station_id", "date", "precip_mm"])
    if frame.empty:
        raise ValueError(f"No valid PRECIP value in {year}")
    frame["in_catalogue"] = frame["station_id"].isin(catalogue_ids)
    return frame


def location_maps(catalogue, selected_ids, paired_ids, output, year, dpi):
    ccrs, _ = require_cartopy()
    selected = catalogue[catalogue["station_id"].isin(selected_ids)]
    specs = [
        (catalogue, f"SMN catalogue ({len(catalogue):,} stations)", "#6b7280", 3.5,
         f"station_locations_catalogue_{year}"),
        (selected, f"Stations with valid {year} precipitation ({len(selected):,})", "#0068b5", 5.0,
         f"station_locations_selected_{year}"),
    ]
    written = []
    for subset, title, color, size, stem in specs:
        fig, axis = plt.subplots(figsize=(7.0, 5.8), subplot_kw={"projection": ccrs.PlateCarree()},
                                 constrained_layout=True)
        transform = add_map_context(axis)
        axis.scatter(subset["longitude"], subset["latitude"], s=size, c=color, alpha=0.55, linewidths=0,
                     transform=transform)
        if stem.startswith("station_locations_selected") and paired_ids:
            paired = catalogue[catalogue["station_id"].isin(paired_ids)]
            axis.scatter(paired["longitude"], paired["latitude"], s=7, facecolors="none", edgecolors="#d62728",
                         linewidths=0.35, transform=transform, label=f"Paired sample ({len(paired):,})")
            axis.legend(loc="lower left", fontsize=7, frameon=True)
        axis.set_title(title, fontsize=10)
        written += save_figure(fig, output, stem, dpi)
    return written


def availability(daily, year: int, end: date, output_root: Path, figure_output: Path, dpi: int):
    import pandas as pd
    from matplotlib.colors import ListedColormap

    days = [date(year, 1, 1) + timedelta(days=offset) for offset in range((end - date(year, 1, 1)).days + 1)]
    stations = sorted(daily["station_id"].unique(), key=int)
    matrix = np.zeros((len(days), len(stations)), dtype=np.uint8)
    day_index = {day: row for row, day in enumerate(days)}
    station_index = {station: column for column, station in enumerate(stations)}
    for station, day in zip(daily["station_id"], daily["date"]):
        if day in day_index:
            matrix[day_index[day], station_index[station]] = 1
    frame = pd.DataFrame(matrix, columns=stations)
    frame.insert(0, "date", [day.isoformat() for day in days])
    paths = [atomic_to_csv(frame, output_root / f"availability_matrix_{year}.csv")]
    x_step = max(1, math.ceil(len(stations) / 50))
    x_positions = list(range(0, len(stations), x_step))
    months = [date(year, month, 1) for month in range(1, 13) if date(year, month, 1) <= end]
    for background, foreground, missing, present, stem, legend in (
            ("white", "black", "#eeeeee", "#0068b5", f"grafica_disponibilidad_estaciones_{year}_fondo_blanco",
             "light gray"),
            ("black", "white", "#000000", "#29b6f6", f"grafica_disponibilidad_estaciones_{year}", "black")):
        fig, axis = plt.subplots(figsize=(12, 14), constrained_layout=True)
        fig.patch.set_facecolor(background)
        axis.set_facecolor(background)
        axis.imshow(matrix, aspect="auto", interpolation="nearest", cmap=ListedColormap([missing, present]),
                    vmin=0, vmax=1)
        axis.set_title(f"Daily SMN precipitation availability in {year}\n"
                       f"Blue = available, {legend} = not available", color=foreground)
        axis.set_xlabel("Weather station number", color=foreground)
        axis.set_ylabel(f"Day of {year}", color=foreground)
        axis.set_xticks(x_positions, [stations[index] for index in x_positions], rotation=60, fontsize=6)
        axis.set_yticks([(month - days[0]).days for month in months], [month.isoformat() for month in months])
        axis.tick_params(colors=foreground)
        for spine in axis.spines.values():
            spine.set_color(foreground)
        figure_output.mkdir(parents=True, exist_ok=True)
        path = figure_output / f"{stem}.png"
        fig.savefig(path, dpi=dpi, facecolor=background)
        plt.close(fig)
        paths.append(path)
    return paths


def monthly(daily, year: int, end: date, min_coverage: float, output_root: Path, figure_output: Path, dpi: int):
    import pandas as pd

    frame = daily.assign(month=pd.to_datetime(daily["date"]).dt.month)
    frame = frame[pd.to_datetime(frame["date"]).dt.date <= end]
    aggregates = frame.groupby(["station_id", "month"]).agg(total_mm=("precip_mm", "sum"),
                                                            valid_days=("precip_mm", "size")).reset_index()
    aggregates["required_days"] = aggregates["month"].map(
        lambda month: int(np.ceil(monthrange(year, int(month))[1] * min_coverage)))
    complete = aggregates[aggregates["valid_days"] >= aggregates["required_days"]]
    months = range(1, end.month + 1)
    table = complete.groupby("month").agg(
        median_mm=("total_mm", "median"), q25_mm=("total_mm", lambda v: v.quantile(0.25)),
        q75_mm=("total_mm", lambda v: v.quantile(0.75)), stations=("station_id", "nunique")).reindex(months)
    table = table.reset_index()
    x = np.arange(len(table))
    median = table["median_mm"].to_numpy(float)
    fig, axis = plt.subplots(figsize=(10.5, 5.2), constrained_layout=True)
    axis.bar(x, median, color="#1565c0", alpha=0.88, label="Median station monthly total")
    axis.errorbar(x, median, yerr=[median - table["q25_mm"].to_numpy(float), table["q75_mm"].to_numpy(float) - median],
                  fmt="none", ecolor="#111827", capsize=3, label="Interquartile range")
    axis.set_xticks(x, [MONTHS[month - 1] for month in table["month"]])
    axis.set(ylabel="Monthly precipitation (mm)", xlabel=f"Month of {year}")
    axis.grid(axis="y", alpha=0.25)
    second = axis.twinx()
    second.plot(x, table["stations"], color="#d62728", marker="o", linewidth=1.4, label="Eligible station-months")
    second.set_ylabel(f"Stations with at least {min_coverage:.0%} valid days")
    handles = axis.get_legend_handles_labels()
    extra = second.get_legend_handles_labels()
    axis.legend(handles[0] + extra[0], handles[1] + extra[1], loc="upper left", fontsize=8)
    paths = save_figure(fig, figure_output, f"monthly_observed_precipitation_{year}", dpi)
    paths.append(atomic_to_csv(table, output_root / f"monthly_observed_precipitation_{year}.csv"))
    return paths


def main(argv=None) -> int:
    import pandas as pd

    args = parse_args(argv)
    end = args.end_date or date(args.year, 12, 31)
    catalogue = pd.DataFrame([{"station_id": s.station_id, "name": s.name, "state": s.state,
                               "latitude": s.latitude, "longitude": s.longitude}
                              for s in read_kmz_catalogue(args.kmz)])
    daily = read_observations(args.smn_root, set(catalogue["station_id"]), args.year)
    daily = daily[daily["in_catalogue"]].drop(columns="in_catalogue")
    summary = daily.groupby("station_id").agg(valid_days=("date", "size"), first_date=("date", "min"),
                                             last_date=("date", "max")).reset_index()
    written = [atomic_to_csv(summary, args.output_root / f"stations_with_precipitation_{args.year}.csv")]
    paired_ids = set()
    if args.paired_stations and args.paired_stations.is_file():
        paired_ids = set(pd.read_csv(args.paired_stations, usecols=["station_id"], dtype={"station_id": str})
                         ["station_id"].str.zfill(5))
    if not args.skip_maps:
        written += location_maps(catalogue, set(summary["station_id"]), paired_ids, args.figure_output,
                                 args.year, args.dpi)
    written += availability(daily, args.year, end, args.output_root, args.figure_output, args.availability_dpi)
    written += monthly(daily, args.year, end, args.monthly_min_coverage, args.output_root, args.figure_output, args.dpi)
    written.append(macro_file(args.latex_output / "report_values_observations.tex", GENERATOR, [
        ("CatalogueStations", integer(len(catalogue))),
        ("StationsWithPrecip", integer(len(summary))),
        ("PairedSampleStations", integer(len(paired_ids)) if paired_ids else "--"),
    ]))
    print("\n".join(str(path) for path in written), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_main(main))

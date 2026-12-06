#!/usr/bin/env python3
"""Cell-by-cell view of a WN3 accumulation (illustrative manuscript figure).

Left panel: the field downloaded by ``download/download_wn3_cell_field.py``
(by default the sum of hourly p90 over lead hours 1-72 of a 12 UTC run) over
Mexico, with state and national borders. Right panel: an enlargement in which
every 0.1 degree WN3 cell is drawn as a square, with municipal boundaries and
the target municipality highlighted (default: Las Margaritas, Chiapas).

Municipal polygons come from a polygon shapefile such as the OCHA/HDX
``mex_admin2`` boundaries (fields ``adm1_pcode`` and ``adm2_pcode``).

Example::

    python comparisons/figure_cell_by_cell.py \
        --field data/wn3_cell_field/20260922T1200Z_p90_072h.npz \
        --municipalities data/municipalities/mex_admin2.shp
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installation

from wn3smn.cli import DATA_ROOT, PAPER_ROOT, positive_int, run_main  # noqa: E402
from wn3smn.plotting import plt  # noqa: E402
from wn3smn.shapefile import derive_borders, read_dbf, read_shapes  # noqa: E402

RAIN_BOUNDS = (0.1, 1, 5, 10, 25, 50, 100, 150, 200, 300, 400, 500, 750)
RAIN_COLORS = ("#DDF5FF", "#A7E8FF", "#64C9FF", "#2E8DE6", "#73FF00", "#00B51A", "#FFF200", "#FFD02A",
               "#FF8A2A", "#FF1010", "#990000", "#F12FCD", "#8A008A")
RAIN_LABELS = ("0.1-1", "1-5", "5-10", "10-25", "25-50", "50-100", "100-150", "150-200", "200-300",
               "300-400", "400-500", "500-750", ">=750")
SEA, MUTED = "#eef5f8", "#5b6670"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--field", type=Path, default=DATA_ROOT / "wn3_cell_field" / "20260922T1200Z_p90_072h.npz")
    parser.add_argument("--municipalities", type=Path, default=DATA_ROOT / "municipalities" / "mex_admin2.shp")
    parser.add_argument("--state-field", default="adm1_pcode")
    parser.add_argument("--code-field", default="adm2_pcode")
    parser.add_argument("--target", default="MX07052", help="Code of the highlighted municipality.")
    parser.add_argument("--zoom", type=float, nargs=4, metavar=("WEST", "EAST", "SOUTH", "NORTH"),
                        default=(-92.55, -90.95, 15.75, 16.95))
    parser.add_argument("--extent", type=float, nargs=4, metavar=("WEST", "EAST", "SOUTH", "NORTH"),
                        default=(-118.6, -86.4, 14.3, 32.9))
    parser.add_argument("--figure-output", type=Path, default=PAPER_ROOT / "figures")
    parser.add_argument("--name", default="figura_02_celdas_municipio")
    parser.add_argument("--dpi", type=positive_int, default=600)
    return parser.parse_args(argv)


def classify(values: np.ndarray) -> np.ndarray:
    """Index of the colour class (-1 below the first bound or missing)."""
    index = np.searchsorted(np.asarray(RAIN_BOUNDS), values, side="right") - 1
    return np.where(np.isfinite(values), index, -1)


def draw_cells(axis, longitude, latitude, classes, extent, step, edge="none", linewidth=0.0):
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle

    west, east, south, north = extent
    lon_grid, lat_grid = np.meshgrid(longitude, latitude)
    mask = ((classes >= 0) & (lon_grid > west - step) & (lon_grid < east + step)
            & (lat_grid > south - step) & (lat_grid < north + step))
    patches = [Rectangle((x - step / 2, y - step / 2), step, step) for x, y in zip(lon_grid[mask], lat_grid[mask])]
    axis.add_collection(PatchCollection(patches, facecolors=[RAIN_COLORS[k] for k in classes[mask]],
                                        edgecolors=edge, linewidths=linewidth, zorder=2))


def draw_borders(axis, borders, extent, state_width=0.25, national_width=0.45):
    from matplotlib.collections import LineCollection

    west, east, south, north = extent
    for key, width in (("state", state_width), ("national", national_width)):
        segments = borders[key]
        if not len(segments):
            continue
        mask = ((segments[:, :, 0] > west - 1).any(1) & (segments[:, :, 0] < east + 1).any(1)
                & (segments[:, :, 1] > south - 1).any(1) & (segments[:, :, 1] < north + 1).any(1))
        axis.add_collection(LineCollection(segments[mask], colors="#222222", linewidths=width, zorder=5))


def main(argv=None) -> int:
    from matplotlib.path import Path as PolygonPath
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    args = parse_args(argv)
    data = np.load(args.field)
    values = np.asarray(data["value"], dtype=float)
    longitude, latitude = np.asarray(data["longitude"], float), np.asarray(data["latitude"], float)
    metadata = json.loads(str(data["metadata"]))
    step = abs(float(np.median(np.diff(longitude))))
    classes = classify(values)

    if not args.municipalities.is_file():
        raise FileNotFoundError(f"Municipal shapefile not found: {args.municipalities}")
    records = read_dbf(args.municipalities.with_suffix(".dbf"))
    shapes = read_shapes(args.municipalities)
    borders = derive_borders(records, shapes, args.state_field)
    codes = [record.get(args.code_field, "") for record in records]
    if args.target not in codes:
        raise ValueError(f"Municipality {args.target} not found in field {args.code_field}")
    target = codes.index(args.target)
    west, east, south, north = args.zoom

    fig = plt.figure(figsize=(17 / 2.54, 9.6 / 2.54))
    ax0 = fig.add_axes([0.075, 0.18, 0.405, 0.70])
    ax1 = fig.add_axes([0.555, 0.13, 0.29, 0.79])
    legend = fig.add_axes([0.87, 0.13, 0.13, 0.79])
    legend.axis("off")

    ax0.set_facecolor(SEA)
    draw_cells(ax0, longitude, latitude, classes, args.extent, step)
    draw_borders(ax0, borders, args.extent)
    ax0.add_patch(Rectangle((west, south), east - west, north - south, fill=False, ec="black", lw=1.1, zorder=8))
    ax0.set_xlim(args.extent[0], args.extent[1])
    ax0.set_ylim(args.extent[2], args.extent[3])
    ax0.set_aspect(1 / math.cos(math.radians((args.extent[2] + args.extent[3]) / 2)))
    ax0.xaxis.set_major_locator(MultipleLocator(10))
    ax0.yaxis.set_major_locator(MultipleLocator(5))
    ax0.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):g}°W" if v < 0 else f"{v:g}°E"))
    ax0.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}°N"))
    ax0.tick_params(length=2.5, width=0.5, labelsize=7.5)

    draw_cells(ax1, longitude, latitude, classes, args.zoom, step, edge="white", linewidth=0.45)
    for index, (record, shape) in enumerate(zip(records, shapes)):
        if shape is None:
            continue
        bbox = shape[0]
        if bbox[2] < west or bbox[0] > east or bbox[3] < south or bbox[1] > north:
            continue
        for ring in shape[1]:
            if index == target:
                ax1.plot(ring[:, 0], ring[:, 1], color="black", lw=1.5, zorder=7)
            else:
                ax1.plot(ring[:, 0], ring[:, 1], color="#4a4a4a", lw=0.45, zorder=6)
    ax1.set_xlim(west, east)
    ax1.set_ylim(south, north)
    middle = (south + north) / 2
    ax1.set_aspect(1 / math.cos(math.radians(middle)))
    ax1.xaxis.set_major_locator(MultipleLocator(0.5))
    ax1.yaxis.set_major_locator(MultipleLocator(0.5))
    ax1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.1f}°W"))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}°N"))
    ax1.tick_params(length=2.5, width=0.5, labelsize=7.5)
    length = 10 / (111.32 * math.cos(math.radians(middle)))
    x0, y0 = west + 0.06, south + 0.07
    ax1.add_patch(Rectangle((x0 - 0.03, y0 - 0.045), length + 0.06, 0.15, fc="white", ec="none", alpha=0.9, zorder=9))
    ax1.plot([x0, x0 + length], [y0, y0], color="black", lw=2.0, solid_capstyle="butt", zorder=10)
    ax1.text(x0 + length / 2, y0 + 0.025, "10 km", ha="center", va="bottom", fontsize=7.5, zorder=10)

    # Label the wettest and driest classified cells inside the target municipality.
    lon_grid, lat_grid = np.meshgrid(longitude, latitude)
    inside = np.zeros(lon_grid.shape, dtype=bool)
    points = np.column_stack([lon_grid.ravel(), lat_grid.ravel()])
    for ring in shapes[target][1]:
        inside |= PolygonPath(ring).contains_points(points).reshape(lon_grid.shape)
    candidates = np.argwhere(inside & (classes >= 0))
    if len(candidates):
        ranked = sorted(candidates, key=lambda rc: values[rc[0], rc[1]])
        for (row, column), (dx, dy) in ((ranked[0], (-0.20, 0.30)), (ranked[-1], (0.15, -0.38))):
            x, y = lon_grid[row, column], lat_grid[row, column]
            ax1.add_patch(Rectangle((x - step / 2, y - step / 2), step, step, fill=False, ec="black", lw=1.0, zorder=11))
            ax1.annotate(f"{RAIN_LABELS[classes[row, column]]} mm", xy=(x, y), xytext=(x + dx, y + dy), fontsize=7.5,
                         ha="center", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=MUTED, lw=0.5),
                         arrowprops=dict(arrowstyle="-", color="black", lw=0.7), zorder=12)

    band = metadata.get("description", "WN3 accumulation")
    legend.set_xlim(0, 1)
    legend.set_ylim(0, 1)
    legend.text(0, 1.0, "Hourly p90\nsum (mm)" if "p90" in band else "Accumulation\n(mm)", fontsize=7.8,
                fontweight="bold", va="top")
    height = 0.058
    for k, (color, label) in enumerate(zip(reversed(RAIN_COLORS), reversed(RAIN_LABELS))):
        y = 0.83 - k * height
        legend.add_patch(Rectangle((0, y - height + 0.008), 0.28, height - 0.012, fc=color, ec="#8a8a8a", lw=0.3))
        legend.text(0.36, y - height / 2 + 0.004, label, fontsize=7.3, va="center")
    legend.text(0, 0.0, "No color:\n< 0.1 mm", fontsize=7, color=MUTED, va="bottom")

    args.figure_output.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(args.figure_output / f"{args.name}.{suffix}", dpi=args.dpi)
    plt.close(fig)
    print(f"Saved {args.figure_output / args.name}.png/.pdf ({band}, init {metadata.get('init_utc')})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_main(main))

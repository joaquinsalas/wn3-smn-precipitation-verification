"""Plotting helpers shared by the figure scripts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .constants import MEXICO_EXTENT  # noqa: E402

#: Categorical palette (colour-blind safe ordering).
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8e44ad")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

PRODUCT_COLORS = {
    "gfs": "#111111",
    "wn3_raw_mean": "#0072B2",
    "wn3_raw_median": "#56B4E9",
    "wn3_percentile_mean": "#D55E00",
    "wn3_percentile_median": "#E69F00",
}
PRODUCT_MARKERS = {
    "gfs": "o",
    "wn3_raw_mean": "s",
    "wn3_raw_median": "^",
    "wn3_percentile_mean": "D",
    "wn3_percentile_median": "v",
}


def save_figure(figure, output: Path, stem: str, dpi: int, close: bool = True) -> list[Path]:
    """Save ``stem.png`` and a vector ``stem.pdf``."""
    output.mkdir(parents=True, exist_ok=True)
    paths = [output / f"{stem}.png", output / f"{stem}.pdf"]
    figure.savefig(paths[0], dpi=dpi, bbox_inches="tight")
    figure.savefig(paths[1], bbox_inches="tight")
    if close:
        plt.close(figure)
    return paths


def style_axis(axis) -> None:
    axis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(MUTED)
    axis.tick_params(colors=MUTED, labelcolor=INK)


def require_cartopy():
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "Station maps require cartopy (pip install cartopy) or use --skip-maps"
        ) from exc
    return ccrs, cfeature


def add_map_context(axis, extent=MEXICO_EXTENT):
    ccrs, cfeature = require_cartopy()
    transform = ccrs.PlateCarree()
    axis.set_extent(list(extent), crs=transform)
    axis.add_feature(cfeature.LAND, facecolor="#f5f1e8", zorder=0)
    axis.add_feature(cfeature.OCEAN, facecolor="#dceef8", zorder=0)
    axis.add_feature(cfeature.COASTLINE, linewidth=0.55, edgecolor="#333333")
    axis.add_feature(cfeature.BORDERS, linewidth=0.65, edgecolor="#222222")
    grid = axis.gridlines(draw_labels=True, linewidth=0.25, color="gray", alpha=0.5)
    grid.top_labels = False
    grid.right_labels = False
    grid.xlabel_style = {"size": 7}
    grid.ylabel_style = {"size": 7}
    return transform


def colour_limits(values, kind: str) -> tuple[float, float]:
    """Robust colour limits: symmetric for biases, [0, 1] for coverage."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        raise ValueError("No finite values to map")
    if kind == "symmetric":
        limit = max(0.1, float(np.percentile(np.abs(finite), 95)))
        return -limit, limit
    if kind == "unit":
        return 0.0, 1.0
    return 0.0, max(0.1, float(np.percentile(finite, 95)))

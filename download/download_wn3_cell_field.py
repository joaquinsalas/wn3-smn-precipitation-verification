#!/usr/bin/env python3
"""Download one gridded WN3 accumulation over Mexico (illustrative figure).

The manuscript illustrates the cell-by-cell structure of WN3 with the sum of
the hourly p90 precipitation over lead hours 1-72 of one 12 UTC
initialization. This program sums the requested Earth Engine band over lead
hours 1..H in the native 0.1 degree grid and stores the cell centres and
values (mm) in a compressed ``.npz`` file used by
``comparisons/figure_cell_by_cell.py``.

Example::

    python download/download_wn3_cell_field.py --project MY_EE_PROJECT \
        --init-utc 2026-09-22T12:00:00Z --horizon 72 --band p90
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installation

from wn3smn.cli import DATA_ROOT, positive_int, run_main, utc_time  # noqa: E402
from wn3smn.constants import MEXICO_EXTENT, WN3_EE_BANDS, WN3_EE_COLLECTION  # noqa: E402
from wn3smn.gcloud import default_credentials_path, initialize_earth_engine  # noqa: E402
from wn3smn.io import utc_now  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", required=True, help="Earth Engine (Google Cloud) project.")
    parser.add_argument("--credentials", type=Path, default=default_credentials_path())
    parser.add_argument("--init-utc", type=utc_time, default=utc_time("2026-09-22T12:00:00Z"))
    parser.add_argument("--horizon", type=positive_int, default=72, help="Last lead hour summed.")
    parser.add_argument("--band", choices=[name.removesuffix("_mm") for name in WN3_EE_BANDS], default="p90")
    parser.add_argument("--extent", type=float, nargs=4, metavar=("WEST", "EAST", "SOUTH", "NORTH"),
                        default=list(MEXICO_EXTENT))
    parser.add_argument("--output", type=Path, default=None,
                        help="Output .npz (default: data/wn3_cell_field/<init>_<band>_<H>h.npz).")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    ee = initialize_earth_engine(args.project, args.credentials)
    band = WN3_EE_BANDS[f"{args.band}_mm"]
    start = ee.Date(args.init_utc.isoformat())
    hourly = (ee.ImageCollection(WN3_EE_COLLECTION)
              .filterDate(start, start.advance(1, "minute"))
              .filter(ee.Filter.gte("forecast_hour", 1))
              .filter(ee.Filter.lte("forecast_hour", args.horizon)))
    hours = sorted(int(round(float(value))) for value in hourly.aggregate_array("forecast_hour").getInfo())
    if hours != list(range(1, args.horizon + 1)):
        raise RuntimeError(f"Run {args.init_utc.isoformat()} does not contain lead hours 1..{args.horizon}")
    native = hourly.first().select(band).projection().getInfo()
    transform = native.get("transform")
    if native.get("crs") != "EPSG:4326" or not transform:
        raise RuntimeError(f"Unexpected native projection: {native}")
    x_scale, _, x_origin, _, y_scale, y_origin = transform
    west, east, south, north = args.extent
    # Pixel window that covers the requested extent in the native grid.
    column_0 = math.floor((west - x_origin) / x_scale)
    column_1 = math.ceil((east - x_origin) / x_scale)
    row_0 = math.floor((north - y_origin) / y_scale)
    row_1 = math.ceil((south - y_origin) / y_scale)
    width, height = column_1 - column_0, row_1 - row_0
    image = hourly.select(band).sum().multiply(1000.0).rename("value").toFloat()
    array = ee.data.computePixels({
        "expression": image,
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": width, "height": height},
            "affineTransform": {
                "scaleX": x_scale, "shearX": 0, "translateX": x_origin + column_0 * x_scale,
                "shearY": 0, "scaleY": y_scale, "translateY": y_origin + row_0 * y_scale,
            },
            "crsCode": "EPSG:4326",
        },
    })
    values = np.asarray(array["value"], dtype=np.float32)
    longitudes = x_origin + (column_0 + np.arange(width) + 0.5) * x_scale
    latitudes = y_origin + (row_0 + np.arange(height) + 0.5) * y_scale
    output = args.output or (DATA_ROOT / "wn3_cell_field"
                             / f"{args.init_utc:%Y%m%dT%H%MZ}_{args.band}_{args.horizon:03d}h.npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"created_utc": utc_now(), "collection": WN3_EE_COLLECTION, "band": band,
                "init_utc": args.init_utc.isoformat(), "lead_hours": [1, args.horizon],
                "units": "mm", "description": f"sum of hourly {args.band} over lead hours 1-{args.horizon}",
                "native_projection": native}
    np.savez_compressed(output, value=values, longitude=longitudes, latitude=latitudes,
                        metadata=json.dumps(metadata))
    print(f"Saved {output} ({height} x {width} cells)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_main(main))

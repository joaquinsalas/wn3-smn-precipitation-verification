"""Download helpers that can be tested without network access."""

from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def script(relative: str):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


INDEX = """1:0:d=2026010212:PRMSL:mean sea level:24 hour fcst:
2:1000:d=2026010212:APCP:surface:18-24 hour acc fcst:
3:2000:d=2026010212:APCP:surface:0-1 day acc fcst:
4:3500:d=2026010212:ACPCP:surface:18-24 hour acc fcst:
"""


def test_gfs_running_total_is_selected():
    gfs = script("download/download_gfs.py")
    record = gfs.select_running_apcp(gfs.parse_index(INDEX), 24)
    assert (record.offset, record.end_offset) == (2000, 3499)


def test_gfs_paths_use_the_12_utc_cycle():
    gfs = script("download/download_gfs.py")
    init = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    assert gfs.source_relative_path(init, 96) == "gfs.20260102/12/atmos/gfs.t12z.pgrb2.0p25.f096"
    assert [item.hour for item in gfs.initializations(init.date(), init.date(), 12)] == [12]


def test_gfs_nearest_grid_point():
    gfs = script("download/download_gfs.py")
    grid = gfs.GridDefinition(1440, 721, 90.0, 0.0, 0.25, 0.25)
    flat, latitude, longitude = gfs.nearest_grid_index(19.43, -99.13, grid)
    assert (latitude, longitude) == (19.5, 260.75)
    assert flat == int((90 - 19.5) / 0.25) * 1440 + int(260.75 / 0.25)


def test_wn3_zarr_prefix():
    wn3 = script("download/download_wn3_ensemble.py")
    init = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    assert wn3.run_prefix(init, "01").endswith("/20260102_12hr_01_preds/predictions.zarr")

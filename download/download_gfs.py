#!/usr/bin/env python3
"""Download GFS accumulated precipitation and extract it at SMN stations.

Sub-commands
------------
``download``  For every initialization (12 UTC by default) and horizon
              H in {24, 48, 72, 96} h, read the ``.idx`` index of the 0.25
              degree GRIB2 file on NOAA Open Data (AWS) and transfer only the
              ``APCP:surface`` message whose accumulation interval is exactly
              0-H h, using an HTTP Range request (~0.5 MB instead of ~0.5 GB).
``verify``    Check every expected GRIB message (container, checksum).
``extract``   Decode the messages with ecCodes and write, for each SMN case,
              the value of the nearest 0.25 degree grid point.
``all``       download + verify + extract.

APCP is a running total from the initialization, so the value for horizon H
covers the same window as WN3 lead hours 1..H. Units kg m-2 equal mm.

Example::

    python download/download_gfs.py all --start-date 2026-01-01 --end-date 2026-12-31
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, time as clock_time, timedelta, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installation

from wn3smn.cli import (  # noqa: E402
    DATA_ROOT,
    add_matching_options,
    add_smn_options,
    matching_config,
    nonnegative_int,
    positive_float,
    positive_int,
    run_main,
)
from wn3smn.constants import (  # noqa: E402
    DEFAULT_YEAR,
    GFS_BASE_URL,
    GFS_FALLBACK_URL,
    GFS_MODEL,
    GFS_RESOLUTION,
    GFS_UNITS_MM,
    HORIZONS,
)
from wn3smn.io import (  # noqa: E402
    atomic_csv_rows,
    atomic_json,
    partition_name,
    sha256_file,
    utc_now,
    write_gzip_csv_rows,
)
from wn3smn.matching import base_case_row, build_requests, requests_summary  # noqa: E402
from wn3smn.smn import load_station_observations  # noqa: E402

USER_AGENT = "wn3-smn-verification/1.0"
INDEX_LINE = re.compile(r"^(?P<record>\d+):(?P<offset>\d+):(?P<description>.*)$")
HOUR_ACCUMULATION = re.compile(r":APCP:surface:(?P<start>\d+)-(?P<end>\d+) hour acc fcst:")
DAY_ACCUMULATION = re.compile(r":APCP:surface:(?P<start>\d+)-(?P<end>\d+) days? acc fcst:")


class DownloadError(RuntimeError):
    pass


class GribValidationError(RuntimeError):
    pass


@dataclass(frozen=True)
class IndexRecord:
    record: int
    offset: int
    description: str
    end_offset: int | None = None

    @property
    def byte_count(self) -> int | None:
        return None if self.end_offset is None else self.end_offset - self.offset + 1


@dataclass(frozen=True)
class GridDefinition:
    ni: int
    nj: int
    first_latitude: float
    first_longitude: float
    di: float
    dj: float
    i_scans_negatively: bool = False
    j_scans_positively: bool = False
    j_points_are_consecutive: bool = False
    alternative_row_scanning: bool = False


@dataclass
class DecodedField:
    values: np.ndarray
    grid: GridDefinition
    start_step_h: int
    end_step_h: int
    units: str


# ---------------------------------------------------------------------------
# Index and paths
# ---------------------------------------------------------------------------

def parse_index(text: str) -> list[IndexRecord]:
    records = []
    for line_number, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        match = INDEX_LINE.match(raw.strip())
        if not match:
            raise ValueError(f"Invalid GFS index line {line_number}")
        records.append(IndexRecord(int(match["record"]), int(match["offset"]), match["description"]))
    if not records:
        raise ValueError("Empty GFS index")
    offsets = [item.offset for item in records]
    if offsets != sorted(offsets) or len(offsets) != len(set(offsets)):
        raise ValueError("GFS index offsets are not strictly increasing")
    return [
        IndexRecord(item.record, item.offset, item.description,
                    records[index + 1].offset - 1 if index + 1 < len(records) else None)
        for index, item in enumerate(records)
    ]


def accumulation_interval(description: str) -> tuple[int, int] | None:
    text = ":" + description.lstrip(":")
    match, factor = HOUR_ACCUMULATION.search(text), 1
    if not match:
        match, factor = DAY_ACCUMULATION.search(text), 24
    if not match:
        return None
    return int(match["start"]) * factor, int(match["end"]) * factor


def select_running_apcp(records: Sequence[IndexRecord], horizon_h: int) -> IndexRecord:
    """The APCP surface message accumulated from 0 to H hours (not the 6 h bucket)."""
    matches = [item for item in records if accumulation_interval(item.description) == (0, horizon_h)]
    if len(matches) != 1:
        available = [item.description for item in records if ":APCP:surface:" in item.description]
        raise ValueError(f"Expected one APCP surface 0-{horizon_h} h record; available={available}")
    if matches[0].byte_count is None or matches[0].byte_count <= 0:
        raise ValueError("The selected APCP record has no end offset")
    return matches[0]


def source_relative_path(initialization: datetime, horizon_h: int) -> str:
    day, cycle = initialization.strftime("%Y%m%d"), initialization.strftime("%H")
    return f"gfs.{day}/{cycle}/atmos/gfs.t{cycle}z.pgrb2.{GFS_RESOLUTION}.f{horizon_h:03d}"


def local_grib_path(root: Path, initialization: datetime, horizon_h: int) -> Path:
    name = Path(source_relative_path(initialization, horizon_h)).name
    return (root / "grib" / initialization.strftime("%Y%m%d") / initialization.strftime("%H")
            / f"{name}.apcp_0_{horizon_h:03d}.grib2")


def initializations(start: date, end: date, cycle: int) -> list[datetime]:
    if end < start:
        raise ValueError("--end-date must not precede --start-date")
    days = (end - start).days + 1
    return [datetime.combine(start + timedelta(days=offset), clock_time(cycle), timezone.utc)
            for offset in range(days)]


def selected_initializations(args) -> list[datetime]:
    if getattr(args, "only_init_utc", None):
        if args.only_init_utc.hour != args.cycle:
            raise ValueError("--only-init-utc does not match --cycle")
        return [args.only_init_utc]
    return initializations(args.start_date, args.end_date, args.cycle)


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def validate_grib_container(path: Path, expected_bytes: int | None = None) -> int:
    size = path.stat().st_size
    if expected_bytes is not None and size != expected_bytes:
        raise GribValidationError(f"{path}: {size} bytes, expected {expected_bytes}")
    if size < 16:
        raise GribValidationError(f"{path}: message too small")
    with path.open("rb") as stream:
        if stream.read(4) != b"GRIB":
            raise GribValidationError(f"{path}: does not start with GRIB")
        stream.seek(-4, os.SEEK_END)
        if stream.read(4) != b"7777":
            raise GribValidationError(f"{path}: does not end with 7777")
    return size


def http_get(url: str, timeout: float, retries: int, headers=None, stream=False):
    import requests

    last_error = None
    for attempt in range(retries + 1):
        try:
            response = requests.get(url, timeout=timeout, stream=stream,
                                    headers={"User-Agent": USER_AGENT, **(headers or {})})
            if response.status_code in {429, 500, 502, 503, 504}:
                response.close()
                raise DownloadError(f"transient HTTP {response.status_code}")
            return response
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < retries:
                time.sleep(min(2 ** attempt, 8))
    raise DownloadError(f"{retries + 1} attempts failed for {url}: {last_error}")


def download_one_field(initialization: datetime, horizon_h: int, *, output_root: Path,
                       base_urls: Sequence[str], timeout: float, retries: int, overwrite: bool,
                       publication_lag_h: int, now_utc: datetime | None = None) -> dict[str, object]:
    now = now_utc or datetime.now(timezone.utc)
    destination = local_grib_path(output_root, initialization, horizon_h)
    row: dict[str, object] = {"init_utc": initialization.isoformat(), "horizon_h": horizon_h,
                              "local_path": str(destination.resolve())}
    # Every lead time is published shortly after the run; the lag is the
    # production/dissemination time of the cycle, not the forecast lead.
    available_after = initialization + timedelta(hours=publication_lag_h)
    if now < available_after:
        return {**row, "status": "pending", "available_after_utc": available_after.isoformat()}
    if destination.exists() and not overwrite:
        try:
            return {**row, "status": "existing", "bytes": validate_grib_container(destination),
                    "sha256": sha256_file(destination)}
        except GribValidationError:
            pass
    errors = []
    relative = source_relative_path(initialization, horizon_h)
    for base_url in base_urls:
        source_url = f"{base_url.rstrip('/')}/{relative}"
        try:
            index_response = http_get(source_url + ".idx", timeout, retries)
            try:
                if index_response.status_code != 200:
                    raise DownloadError(f"HTTP {index_response.status_code} for {source_url}.idx")
                record = select_running_apcp(parse_index(index_response.content.decode("utf-8")), horizon_h)
            finally:
                index_response.close()
            response = http_get(source_url, timeout, retries, stream=True,
                                headers={"Range": f"bytes={record.offset}-{record.end_offset}"})
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".part")
            digest, written = hashlib.sha256(), 0
            try:
                if response.status_code != 206:
                    raise DownloadError(f"HTTP {response.status_code}; 206 Partial Content required")
                content_range = response.headers.get("Content-Range", "")
                match = re.fullmatch(r"bytes\s+(\d+)-(\d+)/(?:\d+|\*)", content_range.strip())
                if not match or (int(match.group(1)), int(match.group(2))) != (record.offset, record.end_offset):
                    raise DownloadError(f"Unexpected Content-Range {content_range!r}")
                with temporary.open("wb") as stream:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            stream.write(chunk)
                            digest.update(chunk)
                            written += len(chunk)
                validate_grib_container(temporary, record.byte_count)
                os.replace(temporary, destination)
            finally:
                response.close()
                temporary.unlink(missing_ok=True)
            return {**row, "status": "downloaded", "source_url": source_url, "source_provider": base_url,
                    "index_record": record.record, "index_description": record.description,
                    "byte_start": record.offset, "byte_end": record.end_offset, "bytes": written,
                    "etag": response.headers.get("ETag", ""), "retrieved_utc": utc_now(),
                    "sha256": digest.hexdigest()}
        except Exception as exc:  # noqa: BLE001 - try the fallback provider
            errors.append(f"{base_url}: {type(exc).__name__}: {exc}")
    raise DownloadError("; ".join(errors))


def previous_inventory(path: Path) -> dict[tuple[str, int], dict[str, object]]:
    import csv

    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {}
    for row in rows:
        try:
            result[(str(row["init_utc"]), int(row["horizon_h"]))] = dict(row)
        except (KeyError, ValueError):
            continue
    return result


def download(args) -> None:
    tasks = [(init, horizon) for init in selected_initializations(args) for horizon in HORIZONS]
    inventory_path = args.data_output / "download_inventory_gfs.csv"
    prior = previous_inventory(inventory_path)
    base_urls = [args.base_url] + ([args.fallback_url] if args.fallback_url else [])
    rows, failures = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(download_one_field, init, horizon, output_root=args.data_output,
                            base_urls=base_urls, timeout=args.timeout_seconds, retries=args.retries,
                            overwrite=args.overwrite, publication_lag_h=args.publication_lag_hours): (init, horizon)
            for init, horizon in tasks
        }
        for count, future in enumerate(as_completed(futures), start=1):
            init, horizon = futures[future]
            try:
                row = future.result()
                if row["status"] == "existing":
                    row = {**prior.get((row["init_utc"], horizon), {}), **row}
                rows.append(row)
                print(f"[{count}/{len(tasks)}] {str(row['status']).upper()} {init:%Y-%m-%d %HZ} +{horizon:03d}",
                      flush=True)
            except Exception as exc:  # noqa: BLE001
                failure = {**prior.get((init.isoformat(), horizon), {}), "init_utc": init.isoformat(),
                           "horizon_h": horizon, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                failures.append(failure)
                rows.append(failure)
                print(f"FAILED {failure}", file=sys.stderr, flush=True)
    requested = {(init.isoformat(), horizon) for init, horizon in tasks}
    inventory = rows + [row for key, row in prior.items() if key not in requested]
    inventory.sort(key=lambda row: (str(row["init_utc"]), int(row["horizon_h"])))
    atomic_csv_rows(inventory_path, inventory)
    atomic_json(args.data_output / "download_failures_gfs.json", failures)
    atomic_json(args.data_output / "download_summary_gfs.json", {
        "created_utc": utc_now(), "model": GFS_MODEL, "cycle_utc": args.cycle,
        "start_date": args.start_date.isoformat(), "end_date": args.end_date.isoformat(),
        "horizons_h": list(HORIZONS), "source_priority": base_urls,
        "field": "APCP surface running accumulation 0-H",
        "status_counts": {status: sum(row.get("status") == status for row in rows)
                          for status in ("downloaded", "existing", "pending", "failed")},
    })
    if failures:
        raise RuntimeError(f"{len(failures)} GFS field(s) failed; rerun the same command to retry")


def verify(args) -> None:
    now = datetime.now(timezone.utc)
    inventory = previous_inventory(args.data_output / "download_inventory_gfs.csv")
    rows = []
    for init in selected_initializations(args):
        for horizon in HORIZONS:
            path = local_grib_path(args.data_output, init, horizon)
            size, digest = None, ""
            if path.exists():
                try:
                    size = validate_grib_container(path)
                    digest = sha256_file(path)
                    expected = str(inventory.get((init.isoformat(), horizon), {}).get("sha256", "")).strip()
                    if expected and expected != digest:
                        raise GribValidationError(f"{path}: SHA-256 differs from the inventory")
                    status = "valid"
                except GribValidationError:
                    size, digest, status = None, "", "invalid"
            elif now < init + timedelta(hours=args.publication_lag_hours):
                status = "pending"
            else:
                status = "missing"
            rows.append({"init_utc": init.isoformat(), "horizon_h": horizon, "path": str(path.resolve()),
                         "status": status, "bytes": size, "sha256": digest})
    atomic_csv_rows(args.data_output / "verification_gfs.csv", rows)
    summary = {"created_utc": now.isoformat(), "expected_fields": len(rows),
               **{status: sum(row["status"] == status for row in rows)
                  for status in ("valid", "missing", "invalid", "pending")}}
    summary["complete"] = summary["missing"] == summary["invalid"] == summary["pending"] == 0
    atomic_json(args.data_output / "verification_gfs.json", summary)
    if summary["invalid"] or summary["missing"] or (args.require_complete and summary["pending"]):
        raise RuntimeError(f"Incomplete GFS archive: {summary}")
    print(f"GFS VERIFICATION: {summary}", flush=True)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def decode_apcp_grib(path: Path, expected_init: datetime, expected_horizon_h: int) -> DecodedField:
    try:
        from eccodes import codes_get, codes_get_values, codes_grib_new_from_file, codes_release
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("Install ecCodes and its Python bindings (pip install eccodes)") from exc
    validate_grib_container(path)
    with path.open("rb") as stream:
        message = codes_grib_new_from_file(stream)
        if message is None:
            raise GribValidationError(f"{path}: no GRIB2 message")
        try:
            short_name, name = str(codes_get(message, "shortName")), str(codes_get(message, "name"))
            if short_name not in {"tp", "APCP"} and name.lower() != "total precipitation":
                raise GribValidationError(f"{path}: variable {short_name}/{name}, not APCP")
            if str(codes_get(message, "typeOfLevel")) != "surface" or str(codes_get(message, "stepType")) != "accum":
                raise GribValidationError(f"{path}: not a surface accumulation")
            if str(codes_get(message, "gridType")) != "regular_ll":
                raise GribValidationError(f"{path}: grid is not regular_ll")
            start_step, end_step = int(codes_get(message, "startStep")), int(codes_get(message, "endStep"))
            if (start_step, end_step) != (0, expected_horizon_h):
                raise GribValidationError(f"{path}: interval {start_step}-{end_step}, expected 0-{expected_horizon_h}")
            if str(codes_get(message, "stepUnits")).lower() not in {"1", "h", "hour", "hours"}:
                raise GribValidationError(f"{path}: step units are not hours")
            actual = (int(codes_get(message, "dataDate")), int(codes_get(message, "dataTime")))
            expected = (int(expected_init.strftime("%Y%m%d")), int(expected_init.strftime("%H%M")))
            if actual != expected:
                raise GribValidationError(f"{path}: initialization {actual}, expected {expected}")
            grid = GridDefinition(
                int(codes_get(message, "Ni")), int(codes_get(message, "Nj")),
                float(codes_get(message, "latitudeOfFirstGridPointInDegrees")),
                float(codes_get(message, "longitudeOfFirstGridPointInDegrees")),
                float(codes_get(message, "iDirectionIncrementInDegrees")),
                float(codes_get(message, "jDirectionIncrementInDegrees")),
                bool(codes_get(message, "iScansNegatively")), bool(codes_get(message, "jScansPositively")),
                bool(codes_get(message, "jPointsAreConsecutive")), bool(codes_get(message, "alternativeRowScanning")),
            )
            values = np.asarray(codes_get_values(message), dtype=np.float64)
            units = str(codes_get(message, "units"))
            if units.lower().replace(" ", "") not in GFS_UNITS_MM:
                raise GribValidationError(f"{path}: APCP units {units!r} are not equivalent to mm")
            if (grid.ni, grid.nj) != (1440, 721) or not math.isclose(grid.di, 0.25) \
                    or not math.isclose(grid.dj, 0.25) or not math.isclose(grid.first_latitude, 90.0) \
                    or not math.isclose(grid.first_longitude % 360.0, 0.0, abs_tol=1e-9):
                raise GribValidationError(f"{path}: unexpected geometry for GFS 0.25 degree: {grid}")
            if values.size != grid.ni * grid.nj:
                raise GribValidationError(f"{path}: {values.size} values, expected {grid.ni * grid.nj}")
        finally:
            codes_release(message)
        extra = codes_grib_new_from_file(stream)
        if extra is not None:
            codes_release(extra)
            raise GribValidationError(f"{path}: more than one message")
    return DecodedField(values, grid, start_step, end_step, units)


def nearest_grid_index(latitude: float, longitude: float, grid: GridDefinition) -> tuple[int, float, float]:
    """Flat index and centre of the nearest grid point (no interpolation)."""
    if grid.alternative_row_scanning:
        raise ValueError("alternativeRowScanning is not supported")
    signed_di = -grid.di if grid.i_scans_negatively else grid.di
    raw_i = ((longitude % 360.0 - grid.first_longitude % 360.0 + 540.0) % 360.0 - 180.0) / signed_di
    i = math.floor(raw_i + 0.5) % grid.ni
    signed_dj = grid.dj if grid.j_scans_positively else -grid.dj
    j = math.floor((latitude - grid.first_latitude) / signed_dj + 0.5)
    if not 0 <= j < grid.nj:
        raise ValueError(f"Latitude {latitude} is outside the grid")
    grid_longitude = (grid.first_longitude + i * signed_di) % 360.0
    grid_latitude = grid.first_latitude + j * signed_dj
    flat = i * grid.nj + j if grid.j_points_are_consecutive else j * grid.ni + i
    return flat, grid_latitude, grid_longitude


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((phi2 - phi1) / 2) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 6371.0088 * 2 * math.asin(math.sqrt(a))


def extract_partition(initialization: datetime, requests, data_output: Path) -> list[dict[str, object]]:
    fields = {}
    for horizon in sorted({item.nominal_horizon_h for item in requests}):
        path = local_grib_path(data_output, initialization, horizon)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run 'download' first")
        fields[horizon] = decode_apcp_grib(path, initialization, horizon)
    grids = {field.grid for field in fields.values()}
    if len(grids) != 1:
        raise GribValidationError("The grid changes between horizons")
    grid = grids.pop()
    cells = {}
    rows = []
    for request in requests:
        station = request.station
        if station.station_id not in cells:
            flat, grid_latitude, grid_longitude = nearest_grid_index(station.latitude, station.longitude, grid)
            grid_longitude = grid_longitude if grid_longitude <= 180 else grid_longitude - 360
            cells[station.station_id] = (flat, grid_latitude, grid_longitude,
                                         haversine_km(station.latitude, station.longitude, grid_latitude, grid_longitude))
        flat, grid_latitude, grid_longitude, distance = cells[station.station_id]
        field = fields[request.nominal_horizon_h]
        amount = float(field.values[flat])
        if not math.isfinite(amount) or amount < 0:
            raise GribValidationError(f"Invalid GFS value for {station.station_id}: {amount}")
        row = base_case_row(request)
        row.update({
            "gfs_mm": amount, "gfs_grid_latitude": grid_latitude, "gfs_grid_longitude": grid_longitude,
            "gfs_grid_distance_km": distance,
            "gfs_grib_file": str(local_grib_path(data_output, initialization, request.nominal_horizon_h).resolve()),
            "gfs_accumulation_start_h": field.start_step_h, "gfs_accumulation_end_h": field.end_step_h,
            "gfs_units": field.units, "gfs_grid_resolution_degrees": grid.di,
        })
        rows.append(row)
    return rows


def extract(args) -> None:
    import pandas as pd

    config = matching_config(args)
    stations, observations = load_station_observations(args.smn_root, args.kmz, args.year)
    grouped = build_requests(stations, observations, args.year, config)
    allowed = set(selected_initializations(args))
    grouped = {init: items for init, items in grouped.items() if init in allowed}
    if not grouped:
        raise ValueError("No SMN case falls in the requested initialization period")
    atomic_json(args.data_output / "requests_summary.json",
                {"product": "GFS APCP 0-H", **requests_summary(grouped, config, args.year)})
    case_dir = args.data_output / "cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    failures = []
    items = sorted(grouped.items())
    for number, (init, requests) in enumerate(items, start=1):
        path = case_dir / partition_name(init)
        if path.exists() and not args.overwrite:
            existing = pd.read_csv(path, usecols=["station_id", "observation_date", "nominal_horizon_h", "observation_mm"],
                                   dtype={"station_id": str})
            expected = {(item.station.station_id, item.observation_date.isoformat(), item.nominal_horizon_h,
                         round(item.observation_mm, 6)) for item in requests}
            actual = {(str(row.station_id).zfill(5), str(row.observation_date), int(row.nominal_horizon_h),
                       round(float(row.observation_mm), 6)) for row in existing.itertuples(index=False)}
            if actual == expected:
                print(f"[{number}/{len(items)}] EXISTS {path.name}", flush=True)
                continue
            print(f"[{number}/{len(items)}] UPDATING {path.name}: the SMN requests changed", flush=True)
        try:
            rows = extract_partition(init, requests, args.data_output)
            write_gzip_csv_rows(path, rows)
            print(f"[{number}/{len(items)}] EXTRACTED {path.name}: {len(rows)} cases", flush=True)
        except Exception as exc:  # noqa: BLE001
            failures.append({"init_utc": init.isoformat(), "error": f"{type(exc).__name__}: {exc}"})
            print(f"FAILED {init.isoformat()}: {exc}", file=sys.stderr, flush=True)
    atomic_json(args.data_output / "download_failures.json", failures)
    if failures:
        raise RuntimeError(f"{len(failures)} GFS partition(s) failed")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use YYYY-MM-DD") from exc


def parse_args(argv=None) -> argparse.Namespace:
    from wn3smn.cli import utc_time

    top = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = top.add_subparsers(dest="command", required=True)

    def common(command, smn: bool) -> None:
        command.add_argument("--data-output", type=Path, default=DATA_ROOT / "gfs")
        command.add_argument("--start-date", type=parse_date, default=date(DEFAULT_YEAR, 1, 1),
                             help="First initialization date (default: %(default)s).")
        command.add_argument("--end-date", type=parse_date, default=date(DEFAULT_YEAR, 12, 31),
                             help="Last initialization date (default: %(default)s).")
        command.add_argument("--only-init-utc", type=utc_time, help="Single initialization (smoke test).")
        command.add_argument("--publication-lag-hours", type=nonnegative_int, default=6)
        if smn:
            add_smn_options(command)
            add_matching_options(command, None)
        else:
            command.add_argument("--cycle", type=int, choices=(0, 6, 12, 18), default=12,
                                 help="Synoptic initialization hour in UTC (default: %(default)s).")

    def downloading(command) -> None:
        command.add_argument("--base-url", default=GFS_BASE_URL)
        command.add_argument("--fallback-url", default=GFS_FALLBACK_URL)
        command.add_argument("--workers", type=positive_int, default=6)
        command.add_argument("--timeout-seconds", type=positive_float, default=90.0)
        command.add_argument("--retries", type=nonnegative_int, default=4)

    command = commands.add_parser("download", help="Byte-range download of APCP 0-H messages.")
    common(command, smn=False)
    downloading(command)
    command.add_argument("--overwrite", action="store_true")
    command = commands.add_parser("verify", help="Check the downloaded messages.")
    common(command, smn=False)
    command.add_argument("--require-complete", action="store_true")
    command = commands.add_parser("extract", help="Nearest grid point at every SMN case.")
    common(command, smn=True)
    command.add_argument("--overwrite", action="store_true")
    command = commands.add_parser("all", help="download + verify + extract.")
    common(command, smn=True)
    downloading(command)
    command.add_argument("--overwrite", action="store_true")
    command.add_argument("--require-complete", action="store_true")
    return top.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    args.data_output.mkdir(parents=True, exist_ok=True)
    if args.command in ("download", "all"):
        download(args)
    if args.command in ("verify", "all"):
        verify(args)
    if args.command in ("extract", "all"):
        extract(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_main(main))

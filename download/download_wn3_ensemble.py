#!/usr/bin/env python3
"""Extract the 64 accumulated WeatherNext 3 members at every SMN station.

The complete ensemble is read from the public Zarr archive on Google Cloud
Storage (Requester Pays: a Google Cloud project with billing is required).
Only the 0.1 degree cells nearest to stations with valid observations are
transferred; the global grid is never downloaded.

For every station, observation date and horizon H (24, 48, 72, 96 h) the
program sums the hourly ``total_precipitation_1hr`` values of lead hours
1..H member by member (metres -> millimetres) and writes one row with the
64 accumulated totals and the explicit observation/forecast windows.
One partition is written per initialization (12 UTC by default)::

    DATA_OUTPUT/cases/cases_YYYYMMDDT1200Z.csv.gz

Smoke test (one initialization), then the full run::

    python download/download_wn3_ensemble.py --billing-project MY_PROJECT \
        --only-init-utc 2026-01-02T12:00:00Z
    python download/download_wn3_ensemble.py --billing-project MY_PROJECT

The run is resumable: valid partitions are skipped.
"""

from __future__ import annotations

import argparse
import gzip
import csv
import math
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installation

from wn3smn.cli import (  # noqa: E402
    DATA_ROOT,
    add_matching_options,
    add_smn_options,
    matching_config,
    positive_float,
    positive_int,
    run_main,
    utc_time,
)
from wn3smn.constants import (  # noqa: E402
    AUDIT_COLUMNS,
    ENSEMBLE_MEMBERS,
    HORIZONS,
    MEMBER_COLUMNS,
    WN3_BUCKET,
    WN3_FIRST_INITIALIZATION_UTC,
    WN3_VARIABLE,
    WN3_ZARR_PREFIX,
)
from wn3smn.gcloud import default_credentials_path, google_credentials  # noqa: E402
from wn3smn.io import atomic_json, partition_name, write_gzip_csv_rows  # noqa: E402
from wn3smn.matching import (  # noqa: E402
    Request,
    base_case_row,
    build_requests,
    requests_summary,
    select_initializations,
)
from wn3smn.smn import load_station_observations  # noqa: E402


class PartitionIntegrityError(RuntimeError):
    """A WN3 initialization could not be stored completely."""


FATAL_MARKERS = (
    "chunk manager 'dask' is not available", "credentials file not found",
    "error performing token request", "could not automatically determine credentials",
    "modulenotfounderror", "permission denied", "permissiondenied", "access denied",
    "accessdenied", "forbidden", "unauthenticated", "userprojectmissing", "http 401",
    "http 403", "serviceusage.services.use", "billing disabled", "billing is disabled",
    "expected 64 members", "must be smaller than",
)
TRANSIENT_MARKERS = (
    "timeout", "timed out", "timedout", "request or response body error",
    "connection reset", "connection aborted", "connection error", "dropped connection",
    "temporarily unavailable",
)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_smn_options(parser)
    add_matching_options(parser, WN3_FIRST_INITIALIZATION_UTC)
    parser.add_argument("--data-output", type=Path, default=DATA_ROOT / "wn3_ensemble")
    parser.add_argument("--billing-project", required=True,
                        help="Google Cloud project billed for Requester Pays access.")
    parser.add_argument("--credentials", type=Path, default=default_credentials_path(),
                        help="OAuth (earthengine authenticate) or service-account JSON; "
                             "default: EE_CREDENTIALS_PATH, ~/.config/earthengine/credentials "
                             "or Application Default Credentials.")
    parser.add_argument("--run-suffix", default="01", help="Suffix XX of the *_XX_preds folders.")
    parser.add_argument("--only-init-utc", type=utc_time,
                        help="Process exactly one initialization (smoke test), e.g. 2026-01-02T12:00:00Z.")
    parser.add_argument("--overwrite", action="store_true", help="Recreate existing partitions.")
    parser.add_argument("--gcs-request-timeout-seconds", type=positive_int, default=90)
    parser.add_argument("--gcs-retry-timeout-seconds", type=positive_int, default=240)
    parser.add_argument("--gcs-max-retries", type=positive_int, default=10)
    parser.add_argument("--run-attempts", type=positive_int, default=4,
                        help="Complete attempts per initialization after transient errors.")
    parser.add_argument("--run-retry-backoff-seconds", type=positive_float, default=5.0)
    parser.add_argument("--dask-workers", type=positive_int, default=4,
                        help="Parallel Zarr chunk downloads.")
    return parser.parse_args(argv)


def run_prefix(initialization: datetime, suffix: str) -> str:
    folder = initialization.strftime(f"%Y%m%d_%Hhr_{suffix}_preds")
    return f"{WN3_ZARR_PREFIX}/{folder}/predictions.zarr"


def open_run(initialization: datetime, args: argparse.Namespace):
    if args.gcs_retry_timeout_seconds >= 300:
        raise ValueError("--gcs-retry-timeout-seconds must be smaller than 300")
    if args.gcs_request_timeout_seconds >= args.gcs_retry_timeout_seconds:
        raise ValueError("--gcs-request-timeout-seconds must be smaller than --gcs-retry-timeout-seconds")
    try:
        import obstore
        import xarray as xr
        import zarr
        from obstore.auth.google import GoogleCredentialProvider
    except ImportError as exc:
        raise RuntimeError("Install the download requirements (xarray, zarr, obstore, dask)") from exc
    prefix = run_prefix(initialization, args.run_suffix)
    credentials = google_credentials(args.credentials, args.billing_project)
    store = obstore.store.GCSStore(
        bucket=WN3_BUCKET,
        prefix=prefix,
        credential_provider=GoogleCredentialProvider(credentials=credentials),
        client_options={
            "default_headers": {"x-goog-user-project": args.billing_project},
            "connect_timeout": timedelta(seconds=15),
            "timeout": timedelta(seconds=args.gcs_request_timeout_seconds),
        },
        retry_config={
            "max_retries": args.gcs_max_retries,
            "retry_timeout": timedelta(seconds=args.gcs_retry_timeout_seconds),
            "backoff": {"init_backoff": timedelta(seconds=1), "max_backoff": timedelta(seconds=20), "base": 2},
        },
    )
    return xr.open_zarr(zarr.storage.ObjectStore(store), chunks={}), prefix


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((phi2 - phi1) / 2) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 6371.0088 * 2 * math.asin(math.sqrt(a))


def select_member_hour_block(values: np.ndarray, station_index: int, mask: np.ndarray) -> np.ndarray:
    """One station with axes (member, valid hour).

    Selecting the station first avoids NumPy advanced indexing moving the time
    axis in front of the member axis.
    """
    block = np.asarray(values[station_index])[:, mask]
    if block.ndim != 2:
        raise ValueError(f"Unexpected WN3 block shape {block.shape!r}")
    return block


def extract_partition(ds, requests: list[Request], prefix: str, dask_workers: int) -> list[dict[str, object]]:
    import dask
    import xarray as xr

    stations = {item.station.station_id: item.station for item in requests}
    station_ids = sorted(stations, key=int)
    source = ds[WN3_VARIABLE]
    members = source.sizes.get("sample")
    if members != ENSEMBLE_MEMBERS:
        raise ValueError(f"{prefix}/{WN3_VARIABLE}: expected 64 members in 'sample'; found {members!r}")
    latitudes = xr.DataArray([stations[s].latitude for s in station_ids], dims="station")
    longitudes = xr.DataArray([stations[s].longitude % 360 for s in station_ids], dims="station")
    # Nearest 0.1 degree cell; no spatial interpolation.
    data = source.squeeze(drop=True).sel(lat_0p1=latitudes, lon_0p1=longitudes, method="nearest")
    grid_latitudes = np.asarray(data["lat_0p1"].values, dtype=float)
    grid_longitudes = np.asarray(data["lon_0p1"].values, dtype=float)
    hourly = data.stack(step=("lead_time", "lead_subtime"), create_index=False)
    init64 = np.datetime64(requests[0].init_utc.replace(tzinfo=None), "ns")
    valid = init64 + hourly["lead_time"].values + hourly["lead_subtime"].values
    hourly = hourly.assign_coords(valid_time=("step", valid)).transpose("station", "sample", "step")
    hourly = hourly.isel(step=np.argsort(hourly["valid_time"].values))
    last = init64 + np.timedelta64(max(HORIZONS), "h")
    times = hourly["valid_time"].values
    hourly = hourly.isel(step=(times > init64) & (times <= last))
    valid = np.asarray(hourly["valid_time"].values).astype("datetime64[ns]")
    with dask.config.set(scheduler="threads", num_workers=dask_workers):
        values = np.asarray(hourly.values, dtype=np.float64) * 1000.0  # m -> mm
    index_of = {station_id: index for index, station_id in enumerate(station_ids)}

    rows: list[dict[str, object]] = []
    for request in requests:
        index = index_of[request.station.station_id]
        start = np.datetime64(request.forecast_window_start_utc.replace(tzinfo=None), "ns")
        end = np.datetime64(request.forecast_window_end_utc.replace(tzinfo=None), "ns")
        block = select_member_hour_block(values, index, (valid > start) & (valid <= end))
        if (block.shape != (ENSEMBLE_MEMBERS, request.nominal_horizon_h)
                or not np.all(np.isfinite(block)) or np.any(block < 0)):
            print(f"SKIPPED {request.station.station_id} {request.observation_date} "
                  f"+{request.nominal_horizon_h} h; valid hours={block.shape[1]}", file=sys.stderr)
            continue
        totals = block.sum(axis=1)  # member-wise accumulation over hours 1..H
        grid_longitude = (grid_longitudes[index] + 180) % 360 - 180
        row = base_case_row(request)
        row.update({
            "grid_latitude": grid_latitudes[index],
            "grid_longitude": grid_longitude,
            "station_grid_distance_km": haversine_km(
                request.station.latitude, request.station.longitude, grid_latitudes[index], grid_longitude),
            "wn3_zarr_prefix": prefix,
        })
        row.update({column: totals[member] for member, column in enumerate(MEMBER_COLUMNS)})
        rows.append(row)
    if not rows:
        raise PartitionIntegrityError(f"{prefix}: no valid case out of {len(requests)} requests")
    return rows


def validate_partition_file(path: Path, expected_rows: int | None = None) -> int:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty partition {path}")
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or ())
        if {column for column in columns if column.startswith("member_")} != set(MEMBER_COLUMNS):
            raise ValueError(f"{path}: the partition does not contain exactly the 64 members")
        missing = set(AUDIT_COLUMNS) - columns
        if missing:
            raise ValueError(f"{path}: missing audit columns {sorted(missing)}")
        rows = sum(1 for _ in reader)
    if rows <= 0:
        raise PartitionIntegrityError(f"{path}: no cases")
    if expected_rows is not None and rows != expected_rows:
        raise ValueError(f"{path}: expected {expected_rows} rows, read {rows}")
    return rows


def is_transient(exc: Exception) -> bool:
    message = f"{type(exc).__name__}: {exc}".lower()
    if any(marker in message for marker in TRANSIENT_MARKERS):
        return True
    return re.search(r"\b(?:429|500|502|503|504)\b", message) is not None


def extract_with_retries(args: argparse.Namespace, initialization: datetime, requests: list[Request]):
    for attempt in range(1, args.run_attempts + 1):
        ds = None
        try:
            ds, prefix = open_run(initialization, args)
            return extract_partition(ds, requests, prefix, args.dask_workers)
        except Exception as exc:
            if attempt >= args.run_attempts or not is_transient(exc):
                raise
            delay = min(args.run_retry_backoff_seconds * 2 ** (attempt - 1), 60.0)
            print(f"RETRY {initialization.isoformat()} after transient error "
                  f"({attempt}/{args.run_attempts}); waiting {delay:g} s: {exc}", file=sys.stderr, flush=True)
            time.sleep(delay)
        finally:
            if ds is not None:
                ds.close()
    raise AssertionError("unreachable")


def main(argv=None) -> int:
    args = parse_args(argv)
    args.data_output.mkdir(parents=True, exist_ok=True)
    config = matching_config(args)
    stations, observations = load_station_observations(args.smn_root, args.kmz, args.year)
    grouped = build_requests(stations, observations, args.year, config)
    atomic_json(args.data_output / "requests_summary.json",
                {"product": "WN3 64-member ensemble (Zarr)", **requests_summary(grouped, config, args.year)})
    items = select_initializations(grouped, args.only_init_utc)
    print(f"{len(items)} initialization(s) to process; cycle {args.cycle:02d} UTC", flush=True)

    case_dir = args.data_output / "cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    failures: list[dict[str, str]] = []
    completed = 0
    for number, (initialization, requests) in enumerate(items, start=1):
        path = case_dir / partition_name(initialization)
        if path.exists() and not args.overwrite:
            rows = validate_partition_file(path)
            completed += 1
            print(f"[{number}/{len(items)}] EXISTS {path.name} ({rows} cases)", flush=True)
            continue
        print(f"[{number}/{len(items)}] WN3 {initialization.isoformat()} ({len(requests)} cases)", flush=True)
        try:
            rows = extract_with_retries(args, initialization, requests)
            if len(rows) != len(requests):
                raise PartitionIntegrityError(
                    f"Incomplete partition for {initialization.isoformat()}: {len(rows)} of {len(requests)} cases")
            write_gzip_csv_rows(path, rows)
            validate_partition_file(path, expected_rows=len(rows))
            completed += 1
            print(f"SAVED {path.name}: {len(rows)} cases, {path.stat().st_size} bytes", flush=True)
        except Exception as exc:
            failures.append({"init_utc": initialization.isoformat(), "error": f"{type(exc).__name__}: {exc}"})
            print(f"FAILED {initialization.isoformat()}: {exc}", file=sys.stderr, flush=True)
            if isinstance(exc, PartitionIntegrityError) or any(m in str(exc).lower() for m in FATAL_MARKERS):
                atomic_json(args.data_output / "download_failures.json", failures)
                raise RuntimeError("Configuration or dependency error; stopping to avoid repeating it") from exc
    atomic_json(args.data_output / "download_failures.json", failures)
    if failures:
        raise RuntimeError(f"{len(failures)} initialization(s) failed; rerun the same command to retry")
    print(f"DOWNLOAD COMPLETE: {completed} of {len(items)} initializations", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_main(main))

#!/usr/bin/env python3
"""Extract the Earth Engine WN3 percentile-sum product at every SMN station.

The Earth Engine collection ``weathernext_3_0_0_0p1deg`` publishes, for every
forecast hour, the ensemble mean and the p10, p25, p50, p75 and p90 marginal
quantiles of one-hour precipitation, but not the 64 members. For each horizon
H the program sums every band over lead hours 1..H (metres -> millimetres)
and samples the native 0.1 degree cell that contains each station.

The sum of hourly quantiles is *not* a quantile of the accumulated ensemble:
it corresponds to a comonotonic dependence in which every member keeps the
same rank at every hour. Its scores are therefore reported as those of the
"percentile-sum" product.

Example::

    python download/download_wn3_percentiles.py --project MY_EE_PROJECT

The run is resumable: existing partitions are skipped.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installation

from wn3smn.cli import (  # noqa: E402
    DATA_ROOT,
    add_matching_options,
    add_smn_options,
    matching_config,
    positive_int,
    run_main,
    utc_time,
)
from wn3smn.constants import (  # noqa: E402
    HORIZONS,
    WN3_EE_BANDS,
    WN3_EE_COLLECTION,
    WN3_EE_SCALE_M,
    WN3_FIRST_INITIALIZATION_UTC,
)
from wn3smn.gcloud import default_credentials_path, initialize_earth_engine  # noqa: E402
from wn3smn.io import atomic_json, partition_name, read_partitions, write_gzip_csv_rows  # noqa: E402
from wn3smn.matching import (  # noqa: E402
    Request,
    base_case_row,
    build_requests,
    requests_summary,
    select_initializations,
)
from wn3smn.smn import load_station_observations  # noqa: E402

RETRYABLE = ("too many concurrent", "timed out", "timeout", "internal error", "service unavailable",
             "429", "500", "502", "503", "504", "connection")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_smn_options(parser)
    add_matching_options(parser, WN3_FIRST_INITIALIZATION_UTC)
    parser.add_argument("--data-output", type=Path, default=DATA_ROOT / "wn3_percentiles")
    parser.add_argument("--project", required=True, help="Earth Engine (Google Cloud) project.")
    parser.add_argument("--credentials", type=Path, default=default_credentials_path(),
                        help="Earth Engine OAuth or service-account JSON (default: EE_CREDENTIALS_PATH, "
                             "~/.config/earthengine/credentials or Application Default Credentials).")
    parser.add_argument("--only-init-utc", type=utc_time, help="Process exactly one initialization.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--attempts", type=positive_int, default=5, help="Attempts per Earth Engine request.")
    return parser.parse_args(argv)


def with_retries(function, attempts: int, label: str):
    for attempt in range(1, attempts + 1):
        try:
            return function()
        except Exception as exc:  # Earth Engine raises ee.EEException and HTTP errors
            message = str(exc).lower()
            if attempt >= attempts or not any(marker in message for marker in RETRYABLE):
                raise
            delay = min(5.0 * 2 ** (attempt - 1), 120.0)
            print(f"RETRY {label} ({attempt}/{attempts}) in {delay:g} s: {exc}", file=sys.stderr, flush=True)
            time.sleep(delay)
    raise AssertionError("unreachable")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((phi2 - phi1) / 2) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 6371.0088 * 2 * math.asin(math.sqrt(a))


def download_partition(ee, collection, requests: list[Request], attempts: int) -> list[dict[str, object]]:
    initialization: datetime = requests[0].init_utc
    start = ee.Date(initialization.isoformat())
    hourly = (
        collection.filterDate(start, start.advance(1, "minute"))
        .filter(ee.Filter.gte("forecast_hour", 1))
        .filter(ee.Filter.lte("forecast_hour", max(HORIZONS)))
        .sort("forecast_hour")
    )
    hours = with_retries(lambda: hourly.aggregate_array("forecast_hour").getInfo() or [], attempts,
                         f"{initialization:%Y-%m-%dT%HZ} hours")
    hours = [int(round(float(value))) for value in hours]
    expected = list(range(1, max(HORIZONS) + 1))
    if sorted(hours) != expected:
        missing = sorted(set(expected) - set(hours))
        raise RuntimeError(f"Run {initialization.isoformat()} is incomplete up to +{max(HORIZONS)} h; "
                           f"missing hours {missing[:10]}{'...' if len(missing) > 10 else ''}")
    # Sample in the native projection of the product so that the value is the
    # 0.1 degree cell that contains the station (no resampling).
    first_band = next(iter(WN3_EE_BANDS.values()))
    native = with_retries(lambda: hourly.first().select(first_band).projection().getInfo(), attempts,
                          "native projection")

    by_horizon: dict[int, list[Request]] = defaultdict(list)
    for request in requests:
        by_horizon[request.nominal_horizon_h].append(request)

    rows: list[dict[str, object]] = []
    for horizon, local_requests in sorted(by_horizon.items()):
        window = hourly.filter(ee.Filter.gt("forecast_hour", 0)).filter(ee.Filter.lte("forecast_hour", horizon))
        bands = [window.select(band).sum().multiply(1000.0).rename(name).toFloat()
                 for name, band in WN3_EE_BANDS.items()]
        image = ee.Image.cat(bands + [ee.Image.pixelLonLat().rename(["grid_longitude", "grid_latitude"])])
        features = ee.FeatureCollection([
            ee.Feature(ee.Geometry.Point([item.station.longitude, item.station.latitude]),
                       {"station_id": item.station.station_id})
            for item in local_requests
        ])
        reduce_arguments = {"collection": features, "reducer": ee.Reducer.first()}
        if native.get("transform"):
            reduce_arguments.update({"crs": native["crs"], "crsTransform": native["transform"]})
        else:
            reduce_arguments.update({"crs": "EPSG:4326", "scale": WN3_EE_SCALE_M})
        sampled = with_retries(lambda: image.reduceRegions(**reduce_arguments).getInfo(), attempts,
                               f"{initialization:%Y-%m-%dT%HZ} +{horizon} h")
        values = {feature["properties"]["station_id"]: feature["properties"]
                  for feature in sampled.get("features", [])}
        for request in local_requests:
            properties = values.get(request.station.station_id, {})
            if not all(properties.get(name) is not None for name in WN3_EE_BANDS):
                print(f"SKIPPED {request.station.station_id} {request.observation_date} +{horizon} h: "
                      "no Earth Engine value", file=sys.stderr)
                continue
            row = base_case_row(request)
            grid_latitude = properties.get("grid_latitude")
            grid_longitude = properties.get("grid_longitude")
            row.update({
                "grid_latitude": grid_latitude,
                "grid_longitude": grid_longitude,
                "station_grid_distance_km": (
                    haversine_km(request.station.latitude, request.station.longitude, grid_latitude, grid_longitude)
                    if grid_latitude is not None and grid_longitude is not None else float("nan")
                ),
                "ee_collection": WN3_EE_COLLECTION,
            })
            row.update({name: float(properties[name]) for name in WN3_EE_BANDS})
            rows.append(row)
    return rows


def main(argv=None) -> int:
    args = parse_args(argv)
    args.data_output.mkdir(parents=True, exist_ok=True)
    config = matching_config(args)
    ee = initialize_earth_engine(args.project, args.credentials)
    stations, observations = load_station_observations(args.smn_root, args.kmz, args.year)
    grouped = build_requests(stations, observations, args.year, config)
    atomic_json(args.data_output / "requests_summary.json",
                {"product": "WN3 Earth Engine percentile sum", **requests_summary(grouped, config, args.year)})
    items = select_initializations(grouped, args.only_init_utc)
    collection = ee.ImageCollection(WN3_EE_COLLECTION)
    case_dir = args.data_output / "cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    failures, incomplete = [], []
    for number, (initialization, requests) in enumerate(items, start=1):
        path = case_dir / partition_name(initialization)
        if path.exists() and not args.overwrite:
            print(f"[{number}/{len(items)}] EXISTS {path.name}", flush=True)
            continue
        print(f"[{number}/{len(items)}] Earth Engine {initialization.isoformat()} ({len(requests)} cases)", flush=True)
        try:
            rows = download_partition(ee, collection, requests, args.attempts)
            if not rows:
                raise RuntimeError("no case could be sampled")
            write_gzip_csv_rows(path, rows)
            if len(read_partitions([path])) != len(rows):
                raise RuntimeError(f"{path} could not be read back completely")
            if len(rows) != len(requests):
                incomplete.append({"init_utc": initialization.isoformat(), "requested": len(requests),
                                   "written": len(rows)})
            print(f"SAVED {path.name}: {len(rows)} of {len(requests)} cases", flush=True)
        except Exception as exc:
            failures.append({"init_utc": initialization.isoformat(), "error": f"{type(exc).__name__}: {exc}"})
            print(f"FAILED {initialization.isoformat()}: {exc}", file=sys.stderr, flush=True)
    atomic_json(args.data_output / "download_failures.json", failures)
    atomic_json(args.data_output / "incomplete_partitions.json", incomplete)
    if failures:
        raise RuntimeError(f"{len(failures)} initialization(s) failed; rerun the same command to retry")
    print(f"DOWNLOAD COMPLETE: {len(items)} initialization(s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_main(main))

"""Shared fixtures: a small synthetic data set that exercises the pipeline."""

from __future__ import annotations

import sys
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wn3smn.constants import MEMBER_COLUMNS, QUANTILE_LEVELS, QUANTILE_NAMES  # noqa: E402
from wn3smn.io import atomic_json, partition_name, write_gzip_csv_rows  # noqa: E402
from wn3smn.matching import MatchingConfig, base_case_row, build_requests, requests_summary  # noqa: E402
from wn3smn.smn import Station  # noqa: E402

STATIONS = (
    ("09001", 19.43, -99.13, "America/Mexico_City"),
    ("07052", 16.31, -91.98, "America/Mexico_City"),
    ("23001", 21.16, -86.85, "America/Cancun"),
    ("26001", 29.07, -110.95, "America/Hermosillo"),
    ("02001", 32.52, -117.03, "America/Tijuana"),
)


def kmz_bytes() -> bytes:
    placemarks = []
    for station_id, latitude, longitude, _ in STATIONS:
        state = {"09": "df", "07": "chis", "23": "qroo", "26": "son", "02": "bc"}[station_id[:2]]
        url = f"https://smn.conagua.gob.mx/tools/RESOURCES/Normales_Climatologicas/Diarios/{state}/dia{station_id}.txt"
        placemarks.append(
            f"<Placemark><description><![CDATA[<a href='{url}'>DIARIOS</a>]]></description>"
            "<ExtendedData><SchemaData>"
            f"<SimpleData name='CLAVE'>{int(station_id)}</SimpleData>"
            f"<SimpleData name='NOMBRE'>Station {station_id}</SimpleData>"
            f"<SimpleData name='ESTADO'>{state.upper()}</SimpleData>"
            "<SimpleData name='SITUACION'>OPERANDO</SimpleData>"
            f"<SimpleData name='LATITUD'>{latitude}</SimpleData>"
            f"<SimpleData name='LONGITUD'>{longitude}</SimpleData>"
            "</SchemaData></ExtendedData></Placemark>"
        )
    kml = ("<?xml version='1.0' encoding='UTF-8'?><kml xmlns='http://www.opengis.net/kml/2.2'><Document>"
           + "".join(placemarks) + "</Document></kml>")
    return kml.encode("utf-8")


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory):
    """SMN files, a KMZ and case partitions for the three forecast products."""
    root = tmp_path_factory.mktemp("synthetic")
    rng = np.random.default_rng(7)
    kmz = root / "EstacionesClimatologicas.kmz"
    with zipfile.ZipFile(kmz, "w") as archive:
        archive.writestr("doc.kml", kmz_bytes())

    first, last = date(2026, 1, 1), date(2026, 3, 31)
    smn_root = root / "smn"
    observations, stations = {}, {}
    for station_id, latitude, longitude, zone in STATIONS:
        lines = ["ESTACION : " + station_id, "FECHA PRECIP EVAP TMAX TMIN"]
        daily = {}
        day = first
        while day <= last + timedelta(days=4):
            if rng.random() < 0.05:
                lines.append(f"{day.isoformat()} NULO NULO 25.0 10.0")
            else:
                amount = float(np.round(rng.gamma(0.4, 8.0) * (rng.random() < 0.35), 1))
                daily[day] = amount
                lines.append(f"{day.isoformat()} {amount} 4.0 25.0 10.0")
            day += timedelta(days=1)
        path = smn_root / station_id[:2] / f"dia{station_id}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        stations[station_id] = Station(station_id, latitude, longitude, path, zone)
        observations[station_id] = {d: v for d, v in daily.items() if d <= last or d.year == 2026}

    config = MatchingConfig()
    grouped = build_requests(stations, observations, 2026, config)
    products = {name: root / "data" / name for name in ("wn3_ensemble", "wn3_percentiles", "gfs")}
    for name, directory in products.items():
        atomic_json(directory / "requests_summary.json", {"product": name, **requests_summary(grouped, config, 2026)})
        atomic_json(directory / "download_failures.json", [])

    for init, requests in grouped.items():
        ensemble_rows, percentile_rows, gfs_rows = [], [], []
        for request in requests:
            base = base_case_row(request)
            scale = 0.4 * request.observation_mm + 1.0
            members = rng.gamma(0.6, scale / 0.6, size=64) * (rng.random(64) < 0.8)
            ensemble_rows.append({**base, "grid_latitude": request.station.latitude,
                                  "grid_longitude": request.station.longitude, "station_grid_distance_km": 3.0,
                                  **dict(zip(MEMBER_COLUMNS, members))})
            quantiles = np.quantile(members, QUANTILE_LEVELS) * 1.3
            percentile_rows.append({**base, "mean_mm": float(members.mean()),
                                    **{f"{n}_mm": float(q) for n, q in zip(QUANTILE_NAMES, quantiles)}})
            gfs_rows.append({**base, "gfs_mm": float(max(0.0, request.observation_mm + rng.normal(1, 4))),
                             "gfs_grid_latitude": request.station.latitude, "gfs_grid_longitude": request.station.longitude,
                             "gfs_grid_distance_km": 8.0, "gfs_grib_file": "synthetic",
                             "gfs_accumulation_start_h": 0, "gfs_accumulation_end_h": request.nominal_horizon_h,
                             "gfs_units": "kg m**-2", "gfs_grid_resolution_degrees": 0.25})
        for name, rows in (("wn3_ensemble", ensemble_rows), ("wn3_percentiles", percentile_rows), ("gfs", gfs_rows)):
            write_gzip_csv_rows(products[name] / "cases" / partition_name(init), rows)

    return {"root": root, "kmz": kmz, "smn_root": smn_root, "products": products,
            "results": root / "results", "paper": root / "paper", "grouped": grouped}

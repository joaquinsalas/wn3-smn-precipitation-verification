"""Reading the SMN station catalogue (KMZ) and the daily climatological files.

The SMN daily files (``diaNNNNN.txt``) contain one row per date with the
columns ``FECHA PRECIP EVAP TMAX TMIN``. Only ``PRECIP`` is used. ``NULO``
means a missing value and is never replaced by zero.
"""

from __future__ import annotations

import math
import re
import sys
import zipfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Iterable
from xml.etree import ElementTree as ET

DATE_ROW = re.compile(r"^(\d{4})-(\d{2})-(\d{2})\s+(.+?)\s*$")
STATION_FILE = re.compile(r"^dia(\d+)\.txt$", re.IGNORECASE)
NULL_VALUES = {"", "NULO", "NULL", "NA", "N/A", "-"}
DAILY_URL = re.compile(
    r"https://smn\.conagua\.gob\.mx/tools/RESOURCES/"
    r"Normales_Climatologicas/Diarios/([^/'\"<>]+)/([^/'\"<>]+\.txt)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CatalogueStation:
    station_id: str
    name: str
    state: str
    situation: str
    latitude: float
    longitude: float
    state_code: str = ""
    daily_url: str = ""


@dataclass(frozen=True)
class Station:
    station_id: str
    latitude: float
    longitude: float
    source_file: Path
    timezone_name: str


def normalize_station_id(value: object) -> str:
    """SMN keys are compared numerically but kept with five digits."""
    return str(value).strip().zfill(5)


def decode_file(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot decode {path}")


def valid_coordinates(latitude: float, longitude: float) -> bool:
    return (
        math.isfinite(latitude)
        and math.isfinite(longitude)
        and -90.0 <= latitude <= 90.0
        and -180.0 <= longitude <= 180.0
        and not (latitude == 0.0 and longitude == 0.0)
    )


def read_kmz_catalogue(kmz: Path) -> list[CatalogueStation]:
    """Return the stations listed in the official SMN KMZ catalogue."""
    if not kmz.is_file():
        raise FileNotFoundError(f"SMN KMZ catalogue not found: {kmz}")
    with zipfile.ZipFile(kmz) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".kml")]
        if not names:
            raise ValueError(f"{kmz} does not contain a KML document")
        root = ET.fromstring(archive.read(names[0]))
    stations: dict[str, CatalogueStation] = {}
    for placemark in root.findall(".//{*}Placemark"):
        fields = {
            node.get("name"): (node.text or "").strip()
            for node in placemark.findall(".//{*}SimpleData")
        }
        key = fields.get("CLAVE", "")
        if not key:
            continue
        try:
            latitude = float(fields.get("LATITUD", "nan"))
            longitude = float(fields.get("LONGITUD", "nan"))
        except ValueError:
            continue
        if not valid_coordinates(latitude, longitude):
            continue
        description = placemark.find("{*}description")
        text = description.text if description is not None and description.text else ""
        match = DAILY_URL.search(text)
        station_id = normalize_station_id(key)
        stations.setdefault(
            station_id,
            CatalogueStation(
                station_id=station_id,
                name=fields.get("NOMBRE", ""),
                state=fields.get("ESTADO", ""),
                situation=fields.get("SITUACION", ""),
                latitude=latitude,
                longitude=longitude,
                state_code=match.group(1) if match else "",
                daily_url=match.group(0) if match else "",
            ),
        )
    if not stations:
        raise ValueError(f"No station coordinates were read from {kmz}")
    return sorted(stations.values(), key=lambda item: int(item.station_id))


def parse_daily_file(path: Path) -> dict[date, float]:
    """Return valid PRECIP values (mm) by date for one SMN daily file.

    Missing (``NULO``) and negative values are dropped. Dates that appear
    more than once with different values are rejected; identical duplicates
    are kept once.
    """
    values: dict[date, float] = {}
    conflicting: set[date] = set()
    for line in decode_file(path).splitlines():
        row = DATE_ROW.match(line)
        if not row:
            continue
        fields = row.group(4).split()
        if not fields or fields[0].upper() in NULL_VALUES:
            continue
        try:
            day = date(int(row.group(1)), int(row.group(2)), int(row.group(3)))
            amount = float(fields[0].replace(",", "."))
        except ValueError:
            continue
        if not math.isfinite(amount) or amount < 0:
            continue
        if day in values and values[day] != amount:
            conflicting.add(day)
        values[day] = amount
    for day in conflicting:
        values.pop(day, None)
    return values


def station_files(smn_root: Path) -> Iterable[tuple[str, Path]]:
    """Yield ``(station_id, path)`` for every ``diaNNNNN.txt`` below the root."""
    for path in sorted(smn_root.rglob("dia*.txt")):
        match = STATION_FILE.match(path.name)
        if match:
            yield normalize_station_id(match.group(1)), path


def default_timezone_lookup() -> Callable[[float, float], str | None]:
    try:
        from timezonefinder import TimezoneFinder
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("Install timezonefinder (pip install timezonefinder)") from exc
    finder = TimezoneFinder(in_memory=True)
    return lambda latitude, longitude: finder.timezone_at(lat=latitude, lng=longitude)


def load_station_observations(
    smn_root: Path,
    kmz: Path,
    year: int,
    timezone_lookup: Callable[[float, float], str | None] | None = None,
) -> tuple[dict[str, Station], dict[str, dict[date, float]]]:
    """Return stations with at least one valid PRECIP value in ``year``.

    Observations from the following year are retained only so that late
    December cases can be completed; they never create base cases.
    """
    if not smn_root.is_dir():
        raise FileNotFoundError(f"SMN directory not found: {smn_root}")
    catalogue = {station.station_id: station for station in read_kmz_catalogue(kmz)}
    lookup = timezone_lookup or default_timezone_lookup()
    stations: dict[str, Station] = {}
    observations: dict[str, dict[date, float]] = {}
    for station_id, path in station_files(smn_root):
        if station_id not in catalogue:
            continue
        if station_id in stations:
            print(
                f"WARNING: station {station_id} appears in more than one file; "
                f"keeping {stations[station_id].source_file}, ignoring {path}",
                file=sys.stderr,
            )
            continue
        daily = {
            day: value
            for day, value in parse_daily_file(path).items()
            if day.year in (year, year + 1)
        }
        if not any(day.year == year for day in daily):
            continue
        entry = catalogue[station_id]
        timezone_name = lookup(entry.latitude, entry.longitude)
        if not timezone_name:
            print(f"WARNING: no time zone for station {station_id}", file=sys.stderr)
            continue
        stations[station_id] = Station(
            station_id, entry.latitude, entry.longitude, path.resolve(), timezone_name
        )
        observations[station_id] = daily
    if not stations:
        raise ValueError(f"No station with valid PRECIP in {year} was found below {smn_root}")
    return stations, observations

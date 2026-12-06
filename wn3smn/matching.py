"""Temporal matching of SMN daily totals with forecast accumulations.

For each station and base date ``d`` the SMN observation window is defined in
local time (by default the 24 h ending at 08:00 local time on ``d``) and
converted to UTC. The window start is assigned to the nearest forecast
initialization of the selected synoptic cycle (12 UTC by default). The
forecast accumulation over lead hours 1..H from that initialization is then
compared with the sum of H/24 consecutive SMN daily totals beginning on ``d``.

The exact observation and forecast windows, and their signed offsets, are
written to every case so that the temporal alignment can be audited.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from .constants import (
    DEFAULT_CYCLE_HOUR_UTC,
    DEFAULT_SMN_DATE_CONVENTION,
    DEFAULT_SMN_OBSERVATION_HOUR,
    HORIZONS,
    SMN_DATE_CONVENTIONS,
)
from .smn import Station


@dataclass(frozen=True)
class MatchingConfig:
    """Parameters that define the temporal correspondence."""

    cycle_hour_utc: int = DEFAULT_CYCLE_HOUR_UTC
    smn_observation_hour: int = DEFAULT_SMN_OBSERVATION_HOUR
    smn_date_convention: str = DEFAULT_SMN_DATE_CONVENTION
    first_initialization_utc: datetime | None = None
    last_initialization_utc: datetime | None = None
    max_abs_start_offset_h: float | None = None

    def __post_init__(self) -> None:
        if self.cycle_hour_utc not in (0, 6, 12, 18):
            raise ValueError("cycle_hour_utc must be 0, 6, 12 or 18")
        if not 0 <= self.smn_observation_hour <= 23:
            raise ValueError("smn_observation_hour must be in 0..23")
        if self.smn_date_convention not in SMN_DATE_CONVENTIONS:
            raise ValueError(f"smn_date_convention must be one of {SMN_DATE_CONVENTIONS}")

    def describe(self) -> dict[str, object]:
        return {
            "cycle_hour_utc": self.cycle_hour_utc,
            "smn_observation_hour_local": self.smn_observation_hour,
            "smn_date_convention": self.smn_date_convention,
            "smn_date_convention_meaning": (
                "value dated d = 24 h ending at the observation hour on d"
                if self.smn_date_convention == "ending"
                else "value dated d = 24 h starting at the observation hour on d"
            ),
            "initialization_rule": (
                "nearest initialization of the selected cycle to the start of the "
                "local SMN observation window (converted to UTC)"
            ),
            "forecast_window": "lead hours 1..H from the initialization",
            "first_initialization_utc": (
                self.first_initialization_utc.isoformat()
                if self.first_initialization_utc
                else None
            ),
            "last_initialization_utc": (
                self.last_initialization_utc.isoformat()
                if self.last_initialization_utc
                else None
            ),
            "max_abs_start_offset_h": self.max_abs_start_offset_h,
        }


@dataclass(frozen=True)
class Request:
    station: Station
    observation_date: date
    observation_mm: float
    nominal_horizon_h: int
    init_utc: datetime
    observation_window_start_utc: datetime
    observation_window_end_utc: datetime
    forecast_window_start_utc: datetime
    forecast_window_end_utc: datetime


def parse_utc(value: str) -> datetime:
    """Parse an ISO 8601 time with zone (``Z`` accepted) and return UTC."""
    normalized = value.strip()
    if normalized.endswith(("Z", "z")):
        normalized = normalized[:-1] + "+00:00"
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"time must include a zone, e.g. 2026-01-01T12:00:00Z: {value}")
    return parsed.astimezone(timezone.utc).replace(microsecond=0)


def observation_window_start_local(
    day: date, zone: ZoneInfo, observation_hour: int, convention: str
) -> datetime:
    """Local start of the 24 h window represented by the SMN value dated ``day``."""
    if convention == "ending":
        start_day = day - timedelta(days=1)
    elif convention == "starting":
        start_day = day
    else:
        raise ValueError(f"Unknown SMN date convention: {convention}")
    return datetime.combine(start_day, time(observation_hour), zone)


def nearest_cycle_initialization(value: datetime, cycle_hour_utc: int) -> datetime:
    """Nearest initialization at ``cycle_hour_utc`` (ties go to the earlier run)."""
    value = value.astimezone(timezone.utc)
    same_day = datetime.combine(value.date(), time(cycle_hour_utc), timezone.utc)
    candidates = [same_day + timedelta(days=offset) for offset in (-1, 0, 1)]
    return min(candidates, key=lambda item: (abs((item - value).total_seconds()), item))


def hours_between(later: datetime, earlier: datetime) -> float:
    return (later - earlier).total_seconds() / 3600.0


def build_requests(
    stations: dict[str, Station],
    observations: dict[str, dict[date, float]],
    year: int,
    config: MatchingConfig,
    horizons: tuple[int, ...] = HORIZONS,
) -> dict[datetime, list[Request]]:
    """Group verification requests by forecast initialization.

    A case is created only if every SMN daily value needed for the horizon is
    present. Local windows that do not last exactly H hours (clock changes)
    are excluded.
    """
    grouped: dict[datetime, list[Request]] = defaultdict(list)
    excluded_clock_change = 0
    excluded_offset = 0
    for station_id, station in stations.items():
        zone = ZoneInfo(station.timezone_name)
        daily = observations[station_id]
        for day in sorted(daily):
            if day.year != year:
                continue
            local_start = observation_window_start_local(
                day, zone, config.smn_observation_hour, config.smn_date_convention
            )
            start_utc = local_start.astimezone(timezone.utc)
            init = nearest_cycle_initialization(start_utc, config.cycle_hour_utc)
            if config.first_initialization_utc and init < config.first_initialization_utc:
                continue
            if config.last_initialization_utc and init > config.last_initialization_utc:
                continue
            if (
                config.max_abs_start_offset_h is not None
                and abs(hours_between(init, start_utc)) > config.max_abs_start_offset_h
            ):
                excluded_offset += 1
                continue
            for horizon in horizons:
                number_of_days = horizon // 24
                required = [day + timedelta(days=offset) for offset in range(number_of_days)]
                if not all(required_day in daily for required_day in required):
                    continue
                local_end = local_start + timedelta(days=number_of_days)
                end_utc = local_end.astimezone(timezone.utc)
                if end_utc - start_utc != timedelta(hours=horizon):
                    excluded_clock_change += 1
                    continue
                grouped[init].append(
                    Request(
                        station=station,
                        observation_date=day,
                        observation_mm=float(sum(daily[item] for item in required)),
                        nominal_horizon_h=horizon,
                        init_utc=init,
                        observation_window_start_utc=start_utc,
                        observation_window_end_utc=end_utc,
                        forecast_window_start_utc=init,
                        forecast_window_end_utc=init + timedelta(hours=horizon),
                    )
                )
    if excluded_clock_change:
        print(
            f"NOTE: excluded {excluded_clock_change} station-date-horizon windows "
            "that cross a clock change",
            file=sys.stderr,
        )
    if excluded_offset:
        print(
            f"NOTE: excluded {excluded_offset} station-dates whose start offset "
            f"exceeds {config.max_abs_start_offset_h} h",
            file=sys.stderr,
        )
    return dict(grouped)


def request_audit_metadata(request: Request) -> dict[str, object]:
    """Explicit observation/forecast windows and their signed mismatch.

    A positive ``forecast_start_minus_observation_start_h`` means that the
    forecast accumulation begins later than the SMN observation window; a
    negative value means that it begins earlier.
    """
    return {
        "init_utc": request.init_utc.isoformat(),
        "observation_window_start_utc": request.observation_window_start_utc.isoformat(),
        "observation_window_end_utc": request.observation_window_end_utc.isoformat(),
        "forecast_window_start_utc": request.forecast_window_start_utc.isoformat(),
        "forecast_window_end_utc": request.forecast_window_end_utc.isoformat(),
        "observation_window_start_lead_h": hours_between(
            request.observation_window_start_utc, request.init_utc
        ),
        "observation_window_end_lead_h": hours_between(
            request.observation_window_end_utc, request.init_utc
        ),
        "forecast_window_start_lead_h": hours_between(
            request.forecast_window_start_utc, request.init_utc
        ),
        "forecast_window_end_lead_h": hours_between(
            request.forecast_window_end_utc, request.init_utc
        ),
        "forecast_start_minus_observation_start_h": hours_between(
            request.forecast_window_start_utc, request.observation_window_start_utc
        ),
        "forecast_end_minus_observation_end_h": hours_between(
            request.forecast_window_end_utc, request.observation_window_end_utc
        ),
    }


def base_case_row(request: Request) -> dict[str, object]:
    """Columns shared by the case tables of every forecast product."""
    days = request.nominal_horizon_h // 24
    row: dict[str, object] = {
        "station_id": request.station.station_id,
        "observation_date": request.observation_date.isoformat(),
        "observation_days": days,
        "observation_end_date_exclusive": (
            request.observation_date + timedelta(days=days)
        ).isoformat(),
        "observation_mm": request.observation_mm,
        "nominal_horizon_h": request.nominal_horizon_h,
        "timezone": request.station.timezone_name,
        "station_latitude": request.station.latitude,
        "station_longitude": request.station.longitude,
        "source_file": str(request.station.source_file),
    }
    row.update(request_audit_metadata(request))
    return row


def select_initializations(
    grouped: dict[datetime, list[Request]], only_init_utc: datetime | None
) -> list[tuple[datetime, list[Request]]]:
    if not grouped:
        raise ValueError("No verification requests were built from the SMN observations")
    if only_init_utc is None:
        return sorted(grouped.items())
    if only_init_utc not in grouped:
        raise ValueError(
            f"Initialization {only_init_utc.isoformat()} is not required by the SMN "
            f"sample; available range {min(grouped).isoformat()} to {max(grouped).isoformat()}"
        )
    return [(only_init_utc, grouped[only_init_utc])]


def requests_summary(
    grouped: dict[datetime, list[Request]], config: MatchingConfig, year: int
) -> dict[str, object]:
    """Summary written next to the downloaded cases (used to check completeness)."""
    offsets = sorted(
        {
            round(hours_between(item.forecast_window_start_utc, item.observation_window_start_utc), 6)
            for requests in grouped.values()
            for item in requests
        }
    )
    return {
        "year": year,
        "matching": config.describe(),
        "horizons_h": list(HORIZONS),
        "initialization_count": len(grouped),
        "request_count": sum(len(items) for items in grouped.values()),
        "station_count": len({item.station.station_id for items in grouped.values() for item in items}),
        "forecast_start_minus_observation_start_h_values": offsets,
        "initializations": {
            init.isoformat(): len(items) for init, items in sorted(grouped.items())
        },
    }

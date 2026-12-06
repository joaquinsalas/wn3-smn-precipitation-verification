from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from wn3smn.matching import (
    MatchingConfig,
    build_requests,
    nearest_cycle_initialization,
    observation_window_start_local,
    request_audit_metadata,
)
from wn3smn.smn import Station


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


def station(zone: str) -> Station:
    return Station("00001", 19.4, -99.1, Path("dia00001.txt"), zone)


def test_ending_convention_central_mexico():
    start = observation_window_start_local(date(2026, 3, 10), ZoneInfo("America/Mexico_City"), 8, "ending")
    assert start.astimezone(timezone.utc) == utc(2026, 3, 9, 14)
    assert nearest_cycle_initialization(start, 12) == utc(2026, 3, 9, 12)


def test_starting_convention_central_mexico():
    start = observation_window_start_local(date(2026, 3, 10), ZoneInfo("America/Mexico_City"), 8, "starting")
    assert start.astimezone(timezone.utc) == utc(2026, 3, 10, 14)
    assert nearest_cycle_initialization(start, 12) == utc(2026, 3, 10, 12)


def test_offsets_by_time_zone():
    expected = {"America/Cancun": -1.0, "America/Mexico_City": -2.0, "America/Hermosillo": -3.0,
                "America/Tijuana": -4.0}
    for zone, offset in expected.items():
        observations = {"00001": {date(2026, 2, d): 1.0 for d in range(1, 8)}}
        grouped = build_requests({"00001": station(zone)}, observations, 2026, MatchingConfig())
        request = next(iter(grouped.values()))[0]
        assert request.init_utc.hour == 12
        metadata = request_audit_metadata(request)
        assert metadata["forecast_start_minus_observation_start_h"] == offset, zone
        assert metadata["forecast_window_end_lead_h"] == request.nominal_horizon_h


def test_multi_day_totals_and_missing_days():
    observations = {"00001": {date(2026, 2, 1): 1.0, date(2026, 2, 2): 2.0, date(2026, 2, 3): 3.0,
                              date(2026, 2, 5): 5.0}}
    grouped = build_requests({"00001": station("America/Mexico_City")}, observations, 2026, MatchingConfig())
    cases = {(r.observation_date, r.nominal_horizon_h): r.observation_mm for items in grouped.values() for r in items}
    assert cases[(date(2026, 2, 1), 24)] == 1.0
    assert cases[(date(2026, 2, 1), 48)] == 3.0
    assert cases[(date(2026, 2, 1), 72)] == 6.0
    assert (date(2026, 2, 1), 96) not in cases  # 4 Feb is missing


def test_clock_change_is_excluded():
    # US daylight saving time starts on 8 March 2026 in Tijuana.
    observations = {"00001": {date(2026, 3, d): 1.0 for d in range(5, 13)}}
    grouped = build_requests({"00001": station("America/Tijuana")}, observations, 2026, MatchingConfig())
    for items in grouped.values():
        for request in items:
            hours = (request.observation_window_end_utc - request.observation_window_start_utc).total_seconds() / 3600
            assert hours == request.nominal_horizon_h


def test_first_initialization_filter():
    observations = {"00001": {date(2026, 1, d): 0.0 for d in range(1, 6)}}
    config = MatchingConfig(first_initialization_utc=utc(2026, 1, 1))
    grouped = build_requests({"00001": station("America/Mexico_City")}, observations, 2026, config)
    assert min(grouped) == utc(2026, 1, 1, 12)  # base date 2 Jan; 1 Jan would need a 2025 run

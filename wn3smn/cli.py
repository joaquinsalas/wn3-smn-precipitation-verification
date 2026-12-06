"""Command-line options shared by several scripts."""

from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime
from pathlib import Path

from .constants import (
    DEFAULT_CYCLE_HOUR_UTC,
    DEFAULT_SMN_DATE_CONVENTION,
    DEFAULT_SMN_OBSERVATION_HOUR,
    DEFAULT_YEAR,
    SMN_DATE_CONVENTIONS,
)
from .matching import MatchingConfig, parse_utc

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPOSITORY_ROOT / "data"
RESULTS_ROOT = REPOSITORY_ROOT / "results"
PAPER_ROOT = REPOSITORY_ROOT / "paper"
DEFAULT_KMZ = DATA_ROOT / "EstacionesClimatologicas.kmz"
DEFAULT_SMN_ROOT = DATA_ROOT / "smn"


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return number


def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def nonnegative_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be a non-negative finite number")
    return number


def probability(value: str) -> float:
    number = float(value)
    if not 0.0 < number < 1.0:
        raise argparse.ArgumentTypeError("must lie strictly between 0 and 1")
    return number


def utc_time(value: str) -> datetime:
    try:
        return parse_utc(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def add_smn_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--smn-root", type=Path, default=DEFAULT_SMN_ROOT,
                        help="Directory with the downloaded SMN dia*.txt files.")
    parser.add_argument("--kmz", type=Path, default=DEFAULT_KMZ,
                        help="Official SMN station catalogue (EstacionesClimatologicas.kmz).")
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR,
                        help="Year of the base observation dates (default: %(default)s).")


def add_matching_options(parser: argparse.ArgumentParser, first_init_default: str | None) -> None:
    group = parser.add_argument_group("temporal matching")
    group.add_argument("--cycle", type=int, choices=(0, 6, 12, 18), default=DEFAULT_CYCLE_HOUR_UTC,
                       help="Synoptic initialization hour in UTC (default: %(default)s).")
    group.add_argument("--smn-observation-hour", type=int, choices=range(24),
                       default=DEFAULT_SMN_OBSERVATION_HOUR, metavar="HOUR",
                       help="Local hour at which SMN gauges are read (default: %(default)s).")
    group.add_argument("--smn-date-convention", choices=SMN_DATE_CONVENTIONS,
                       default=DEFAULT_SMN_DATE_CONVENTION,
                       help=("'ending': the value dated d is the 24 h ending at the observation "
                             "hour on d (CLICOM); 'starting': the 24 h starting at that hour on d "
                             "(default: %(default)s)."))
    group.add_argument("--first-init-utc", type=utc_time,
                       default=utc_time(first_init_default) if first_init_default else None,
                       help="Ignore initializations earlier than this time.")
    group.add_argument("--last-init-utc", type=utc_time, default=None,
                       help="Ignore initializations later than this time.")
    group.add_argument("--max-abs-start-offset-h", type=nonnegative_float, default=None,
                       help="Optionally exclude station-dates whose forecast start differs "
                            "from the observation start by more than this many hours.")


def matching_config(args: argparse.Namespace) -> MatchingConfig:
    return MatchingConfig(
        cycle_hour_utc=args.cycle,
        smn_observation_hour=args.smn_observation_hour,
        smn_date_convention=args.smn_date_convention,
        first_initialization_utc=args.first_init_utc,
        last_initialization_utc=args.last_init_utc,
        max_abs_start_offset_h=args.max_abs_start_offset_h,
    )


def run_main(function, argv=None) -> int:
    """Run ``function(argv)`` and turn exceptions into a non-zero exit code."""
    try:
        result = function(argv)
        return int(result or 0)
    except KeyboardInterrupt:
        print("Interrupted; rerun the same command to resume.", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - report every failure on the command line
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

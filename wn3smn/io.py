"""File helpers: atomic writes, checksums and case-partition handling."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

from .constants import CASE_KEY_COLUMNS, HORIZONS


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def output_record(path: Path) -> dict[str, object]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _temporary(path: Path) -> Path:
    return path.with_name(path.name + ".part")


def atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(path)
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)
    return path


def atomic_json(path: Path, payload: object) -> Path:
    return atomic_write_text(
        path, json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n"
    )


def atomic_to_csv(frame, path: Path, **kwargs) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(path)
    frame.to_csv(temporary, index=False, **kwargs)
    os.replace(temporary, path)
    return path


def atomic_csv_rows(path: Path, rows: Sequence[dict[str, object]]) -> Path:
    """Write dictionaries as CSV, using the union of their keys as header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        fields.extend(key for key in row if key not in fields)
    temporary = _temporary(path)
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)
    return path


def write_gzip_csv_rows(path: Path, rows: Sequence[dict[str, object]]) -> Path:
    if not rows:
        raise ValueError(f"Refusing to write an empty partition: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(path)
    with gzip.open(temporary, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)
    return path


def partition_name(initialization: datetime) -> str:
    return f"cases_{initialization:%Y%m%dT%H%MZ}.csv.gz"


def case_files(root: Path, label: str = "case") -> list[Path]:
    """Case partitions below ``root`` (or ``root/cases``); unfinished files are fatal."""
    root = root.expanduser()
    case_dir = root / "cases" if (root / "cases").is_dir() else root
    partial = sorted(case_dir.glob("*.part"))
    if partial:
        raise RuntimeError(
            f"{len(partial)} unfinished {label} partition(s) in {case_dir}; rerun the download"
        )
    files = sorted(case_dir.glob("cases_*.csv.gz"))
    if not files:
        raise FileNotFoundError(f"No {label} partitions (cases_*.csv.gz) in {case_dir}")
    return files


def check_against_requests(root: Path, files: Iterable[Path], allow_incomplete: bool) -> dict:
    """Compare the available partitions with ``requests_summary.json``.

    The summary is written by every downloader and lists the initializations
    required by the SMN sample. Scoring an incomplete download is refused
    unless explicitly allowed.
    """
    summary_path = root / "requests_summary.json"
    failures_path = root / "download_failures.json"
    if failures_path.is_file():
        failures = json.loads(failures_path.read_text(encoding="utf-8") or "[]")
        if failures and not allow_incomplete:
            raise RuntimeError(f"{failures_path} lists {len(failures)} failed downloads")
    available = {Path(path).name for path in files}
    if not summary_path.is_file():
        if allow_incomplete:
            return {"requests_summary": None, "available_partitions": len(available)}
        raise FileNotFoundError(
            f"{summary_path} not found; rerun the download or use --allow-incomplete"
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected = {
        partition_name(datetime.fromisoformat(value))
        for value in summary.get("initializations", {})
    }
    missing = sorted(expected - available)
    if missing and not allow_incomplete:
        raise RuntimeError(
            f"{len(missing)} of {len(expected)} required partitions are missing "
            f"(first: {missing[:3]}); rerun the download or use --allow-incomplete"
        )
    return {
        "requests_summary": str(summary_path.resolve()),
        "expected_partitions": len(expected),
        "available_partitions": len(available),
        "missing_partitions": len(missing),
        "matching": summary.get("matching"),
    }


def normalize_case_keys(frame, label: str):
    """Normalize station/date/horizon keys and reject duplicates (in place)."""
    import pandas as pd

    missing = [column for column in CASE_KEY_COLUMNS if column not in frame]
    if missing:
        raise ValueError(f"{label} cases lack key columns: {missing}")
    if frame[list(CASE_KEY_COLUMNS)].isna().any(axis=None):
        raise ValueError(f"{label} cases contain missing keys")
    frame["station_id"] = frame["station_id"].astype(str).str.strip().str.zfill(5)
    frame["observation_date"] = pd.to_datetime(
        frame["observation_date"], errors="raise"
    ).dt.strftime("%Y-%m-%d")
    frame["nominal_horizon_h"] = pd.to_numeric(frame["nominal_horizon_h"], errors="raise").astype(int)
    unexpected = sorted(set(frame["nominal_horizon_h"]) - set(HORIZONS))
    if unexpected:
        raise ValueError(f"{label} cases contain unexpected horizons: {unexpected}")
    duplicated = frame.duplicated(list(CASE_KEY_COLUMNS), keep=False)
    if duplicated.any():
        examples = frame.loc[duplicated, list(CASE_KEY_COLUMNS)].head(5).to_dict("records")
        raise ValueError(f"{label} cases contain duplicated keys: {examples}")
    return frame


def canonical_utc(series):
    """Normalize a column of UTC times to ``YYYY-MM-DDTHH:MM:SS+00:00`` strings."""
    import pandas as pd

    parsed = pd.to_datetime(series, utc=True, errors="raise")
    if parsed.isna().any():
        raise ValueError("Missing UTC times")
    return parsed.dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")


def read_partitions(files: Iterable[Path], **kwargs):
    import pandas as pd

    frames = [pd.read_csv(path, dtype={"station_id": str}, **kwargs) for path in files]
    if not frames:
        raise ValueError("No partitions were supplied")
    return pd.concat(frames, ignore_index=True)

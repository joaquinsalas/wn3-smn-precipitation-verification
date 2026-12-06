#!/usr/bin/env python3
"""Download the SMN daily climatological files linked from the official KMZ.

Only the Python standard library is used. The download is resumable: complete
files are skipped and every file is written to ``*.part`` and renamed only
after it has been received completely.

Example::

    python download/download_smn.py --output data/smn
    python download/download_smn.py --output data/smn --verify-only
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installation

from wn3smn.cli import DEFAULT_KMZ, DEFAULT_SMN_ROOT, positive_float, positive_int, run_main  # noqa: E402
from wn3smn.io import utc_now  # noqa: E402
from wn3smn.smn import read_kmz_catalogue  # noqa: E402

USER_AGENT = "wn3-smn-verification/1.0 (research data downloader)"
PRINT_LOCK = threading.Lock()


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kmz", type=Path, default=DEFAULT_KMZ, help="Official SMN KMZ catalogue.")
    parser.add_argument("--output", type=Path, default=DEFAULT_SMN_ROOT, help="Destination directory.")
    parser.add_argument("--workers", type=positive_int, default=8, help="Concurrent downloads.")
    parser.add_argument("--timeout", type=positive_float, default=60.0, help="HTTP timeout (s).")
    parser.add_argument("--retries", type=positive_int, default=5, help="Attempts per file.")
    parser.add_argument("--overwrite", action="store_true", help="Download existing files again.")
    parser.add_argument("--verify-only", action="store_true",
                        help="Do not download; check the expected inventory against the destination.")
    return parser.parse_args(argv)


def inventory(kmz: Path) -> list[dict[str, str]]:
    """One record per daily file linked from the KMZ (unique destination paths)."""
    records: dict[str, dict[str, str]] = {}
    for station in read_kmz_catalogue(kmz):
        if not station.daily_url:
            continue
        filename = station.daily_url.rsplit("/", 1)[-1]
        relative = f"{station.state_code.lower()}/{filename}"
        records.setdefault(relative.lower(), {
            "station_id": station.station_id,
            "name": station.name,
            "state": station.state,
            "situation": station.situation,
            "state_code": station.state_code,
            "relative_path": relative,
            "url": station.daily_url,
        })
    if not records:
        raise ValueError("No daily-file links were found in the KMZ")
    return sorted(records.values(), key=lambda item: item["relative_path"])


def write_inventory(output: Path, items: list[dict[str, str]]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "inventory.csv"
    temporary = destination.with_suffix(".csv.part")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)
    os.replace(temporary, destination)


def download_one(item: dict[str, str], output: Path, timeout: float, retries: int,
                 overwrite: bool) -> dict[str, object]:
    destination = output / item["relative_path"]
    if not overwrite and destination.is_file() and destination.stat().st_size > 0:
        return {"status": "skipped", "path": str(destination), "bytes": destination.stat().st_size}
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    error = ""
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(item["url"], headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response, temporary.open("wb") as out:
                content_type = response.headers.get_content_type().lower()
                first = response.read(65536)
                if not first:
                    raise OSError("empty response")
                if content_type == "text/html" or first.lstrip().lower().startswith((b"<!doctype html", b"<html")):
                    raise OSError(f"the server returned HTML ({content_type})")
                out.write(first)
                for chunk in iter(lambda: response.read(65536), b""):
                    out.write(chunk)
            size = temporary.stat().st_size
            os.replace(temporary, destination)
            return {"status": "downloaded", "path": str(destination), "bytes": size}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            temporary.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(min(30.0, 2.0 ** (attempt - 1)))
    return {"status": "failed", "path": str(destination), "bytes": 0, "error": error}


def verify(items: list[dict[str, str]], output: Path) -> int:
    missing, empty = [], []
    for item in items:
        path = output / item["relative_path"]
        if not path.exists():
            missing.append(item["relative_path"])
        elif path.stat().st_size == 0:
            empty.append(item["relative_path"])
    complete = len(items) - len(missing) - len(empty)
    print(f"Verification: expected={len(items)}, complete={complete}, "
          f"missing={len(missing)}, empty={len(empty)}", flush=True)
    (output / "verification.json").write_text(
        json.dumps({"expected": len(items), "missing": missing, "empty": empty}, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0 if not missing and not empty else 2


def main(argv=None) -> int:
    args = parse_args(argv)
    items = inventory(args.kmz)
    write_inventory(args.output, items)
    print(f"KMZ: {args.kmz}\nDestination: {args.output}\nDaily files: {len(items)}", flush=True)
    if args.verify_only:
        return verify(items, args.output)

    log_path = args.output / "download_log.jsonl"
    counts = {"downloaded": 0, "skipped": 0, "failed": 0}
    downloaded_bytes = 0
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(download_one, item, args.output, args.timeout, args.retries, args.overwrite): item
            for item in items
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            item = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # keep the batch alive
                result = {"status": "failed", "path": str(args.output / item["relative_path"]),
                          "bytes": 0, "error": f"{type(exc).__name__}: {exc}"}
            status = str(result["status"])
            counts[status] += 1
            if status == "downloaded":
                downloaded_bytes += int(result["bytes"])
            with PRINT_LOCK:
                with log_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"timestamp_utc": utc_now(), "station_id": item["station_id"],
                                             "url": item["url"], **result}, ensure_ascii=False) + "\n")
                rate = completed / max(time.monotonic() - started, 1e-3)
                eta = (len(items) - completed) / rate if rate else 0.0
                suffix = f"; error={result.get('error')}" if status == "failed" else ""
                print(f"[{completed}/{len(items)}] {status.upper():10s} {item['relative_path']} | "
                      f"{rate:.2f} files/s | ETA {eta / 60:.1f} min{suffix}", flush=True)

    summary = {"timestamp_utc": utc_now(), "expected": len(items), **counts,
               "downloaded_bytes": downloaded_bytes,
               "elapsed_seconds": round(time.monotonic() - started, 3)}
    (args.output / "last_run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Summary: " + ", ".join(f"{key}={value}" for key, value in summary.items()), flush=True)
    return 2 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(run_main(main))

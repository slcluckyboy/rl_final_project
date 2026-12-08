"""Download and validate hourly BTCUSDT spot bars from Binance Public Data."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from zipfile import ZipFile


ARCHIVE = "https://data.binance.vision/data/spot"
DOCUMENTATION = "https://github.com/binance/binance-public-data"
COLUMNS = ("timestamp", "open", "high", "low", "close", "volume")
HOUR = timedelta(hours=1)


def parse_month(value):
    if re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", value):
        try:
            return datetime.strptime(value, "%Y-%m").replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    raise argparse.ArgumentTypeError("Enter a valid UTC month as YYYY-MM")


def next_month(month):
    return (month.replace(day=28) + timedelta(days=4)).replace(day=1)


def fetch(url, retries=4):
    for attempt in range(retries):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except HTTPError as error:
            if error.code not in (408, 429, 500, 502, 503, 504):
                raise
            last_error = error
        except (URLError, TimeoutError, OSError) as error:
            last_error = error
        if attempt < retries - 1:
            time.sleep(2**attempt)
    raise RuntimeError(f"Could not retrieve {url} after {retries} attempts") from last_error


def read_month(month):
    return read_archive("monthly", month, next_month(month))


def read_day(day):
    return read_archive("daily", day, day + timedelta(days=1))


def read_archive(frequency, start, end):
    label = start.strftime("%Y-%m" if frequency == "monthly" else "%Y-%m-%d")
    name = f"BTCUSDT-1h-{label}"
    zip_url = f"{ARCHIVE}/{frequency}/klines/BTCUSDT/1h/{name}.zip"
    checksum_url = zip_url + ".CHECKSUM"
    checksum_record = fetch(checksum_url).decode("ascii").split()
    if (
        len(checksum_record) != 2
        or not re.fullmatch(r"[a-fA-F0-9]{64}", checksum_record[0])
        or checksum_record[1].lstrip("*") != f"{name}.zip"
    ):
        raise ValueError(f"{label}: malformed Binance checksum record")
    expected_digest = checksum_record[0].lower()
    archive = fetch(zip_url)
    digest = hashlib.sha256(archive).hexdigest()
    if digest != expected_digest:
        raise ValueError(f"{label}: Binance checksum mismatch")

    # Binance Spot changed both timestamp fields to microseconds on 2025-01-01.
    units_per_second = 1_000_000 if start.year >= 2025 else 1_000
    starting_time = int(start.timestamp()) * units_per_second
    hour_ticks = 3600 * units_per_second
    expected_rows = int((end - start) / HOUR)
    rows = []
    missing_hours = []
    partial = []
    previous_hour = -1
    with ZipFile(io.BytesIO(archive)) as zip_file:
        members = [member for member in zip_file.infolist() if not member.is_dir()]
        if len(members) != 1 or members[0].filename != f"{name}.csv":
            raise ValueError(f"{label}: unexpected Binance archive contents")
        with zip_file.open(members[0]) as member:
            records = csv.reader(io.TextIOWrapper(member, encoding="ascii", newline=""))
            for offset, row in enumerate(records):
                if len(row) != 12:
                    raise ValueError(f"{label} row {offset + 1}: expected 12 kline fields")
                open_time = int(row[0])
                close_time = int(row[6])
                expected_close_time = open_time + hour_ticks - 1
                hour, remainder = divmod(open_time - starting_time, hour_ticks)
                if remainder or not previous_hour < hour < expected_rows:
                    raise ValueError(
                        f"{label} row {offset + 1}: duplicate, unordered, or invalid kline time"
                    )

                opening, high, low, closing, volume = map(float, row[1:6])
                if (
                    not all(math.isfinite(value) for value in (opening, high, low, closing, volume))
                    or not 0 < low <= min(opening, closing) <= max(opening, closing) <= high
                    or volume < 0
                ):
                    raise ValueError(f"{label} row {offset + 1}: invalid OHLCV data")

                missing_hours.extend(range(previous_hour + 1, hour))
                previous_hour = hour
                timestamp = format_timestamp(start + hour * HOUR)
                if close_time != expected_close_time:
                    partial.append(
                        {
                            "timestamp": timestamp,
                            "observed_close_time_raw": close_time,
                            "expected_close_time_raw": expected_close_time,
                        }
                    )
                    continue
                rows.append((timestamp, *row[1:6]))

    missing_hours.extend(range(previous_hour + 1, expected_rows))
    archive_audit = {
        "period": label,
        "rows": len(rows) + len(partial),
        "complete_rows": len(rows),
        "raw_timestamp_unit": "us" if units_per_second == 1_000_000 else "ms",
        "missing_timestamps": [format_timestamp(start + hour * HOUR) for hour in missing_hours],
        "partial_bars": partial,
        "zip_url": zip_url,
        "checksum_url": checksum_url,
        "archive_sha256": digest,
    }
    return rows, archive_audit


def format_timestamp(timestamp):
    return timestamp.strftime("%Y-%m-%dT%H:%M:%SZ")


def download(start, end, output, workers):
    months = []
    month = start
    while month <= end:
        months.append(month)
        month = next_month(month)
    rows = []
    archives = []
    monthly_missing = set()
    monthly_partial = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for month_rows, archive_audit in pool.map(read_month, months):
            rows.extend(month_rows)
            archives.append(archive_audit)
            monthly_missing.update(archive_audit["missing_timestamps"])
            monthly_partial.extend(archive_audit["partial_bars"])
            label = archive_audit["period"]
            print(f"{label} {len(month_rows)} complete hourly bars, checksum verified", flush=True)
        unresolved = monthly_missing | {row["timestamp"] for row in monthly_partial}
        days = sorted({value[:10] for value in unresolved})
        daily_archives = []
        recovered = []
        utc_days = [datetime.fromisoformat(day).replace(tzinfo=timezone.utc) for day in days]
        for daily_rows, daily_audit in pool.map(read_day, utc_days):
            daily_archives.append(daily_audit)
            for row in daily_rows:
                if row[0] in unresolved:
                    rows.append(row)
                    unresolved.remove(row[0])
                    recovered.append(row[0])
        if recovered:
            rows.sort(key=lambda row: row[0])
        print(
            f"Checked {len(daily_archives)} official daily archives. "
            f"Recovered {len(recovered)} hours, {len(unresolved)} unavailable for the hourly dataset.",
            flush=True,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    audit_path = output.with_suffix(".audit.json")
    csv_tmp = audit_tmp = None
    try:
        with NamedTemporaryFile(
            "w", encoding="utf-8", newline="", dir=output.parent, delete=False
        ) as handle:
            csv_tmp = Path(handle.name)
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(COLUMNS)
            writer.writerows(rows)
        audit = {
            "source": "Binance Public Data monthly spot klines",
            "source_documentation": DOCUMENTATION,
            "market": "spot",
            "symbol": "BTCUSDT",
            "interval": "1h",
            "timezone": "UTC",
            "timestamp_semantics": "bar open time",
            "first_bar_open": rows[0][0],
            "last_bar_open": rows[-1][0],
            "coverage_end_exclusive": format_timestamp(month),
            "rows": len(rows),
            "columns": list(COLUMNS),
            "expected_hours": int((month - start) / HOUR),
            "missing_hours": len(unresolved),
            "missing_timestamps": sorted(unresolved),
            "absent_monthly_timestamps": sorted(monthly_missing),
            "partial_monthly_bars": monthly_partial,
            "recovered_from_daily": sorted(recovered),
            "duplicate_timestamps": 0,
            "missing_or_invalid_ohlcv_rows": 0,
            "zero_volume_bars": sum(float(row[5]) == 0 for row in rows),
            "data_sha256": hashlib.sha256(csv_tmp.read_bytes()).hexdigest(),
            "archives_verified": len(archives),
            "archives": archives,
            "fallback_daily_archives": daily_archives,
        }
        with NamedTemporaryFile(
            "w", encoding="utf-8", dir=output.parent, delete=False
        ) as handle:
            audit_tmp = Path(handle.name)
            json.dump(audit, handle, indent=2)
            handle.write("\n")
        csv_tmp.replace(output)
        audit_tmp.replace(audit_path)
    finally:
        for temporary in (csv_tmp, audit_tmp):
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    print(f"Saved {len(rows):,} UTC bars to {output} and audit to {audit_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=parse_month, default="2020-01")
    parser.add_argument("--end", type=parse_month, default="2025-12")
    parser.add_argument("--output", type=Path, default=Path("data/btcusdt_1h.csv"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.start > args.end:
        parser.error("--start must be on or before --end")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output.suffix.lower() != ".csv":
        parser.error("--output must have a .csv extension")
    download(args.start, args.end, args.output, args.workers)


if __name__ == "__main__":
    main()

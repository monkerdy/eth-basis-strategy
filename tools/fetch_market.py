"""Download ETHUSDT spot prices, mark prices and funding rates from Binance."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

HOUR_MS = 3_600_000
SYMBOL = "ETHUSDT"
ENDPOINTS = {
    "spot": "https://api.binance.com/api/v3/klines",
    "mark": "https://fapi.binance.com/fapi/v1/markPriceKlines",
    "funding": "https://fapi.binance.com/fapi/v1/fundingRate",
}


def day_ms(day: str) -> int:
    parsed = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1000)


def iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat().replace(
        "+00:00", "Z"
    )


def fetch_json(url: str, params: dict[str, int | str]) -> list:
    full_url = url + "?" + urlencode(params)
    run = subprocess.run(
        [
            "curl", "--fail", "--silent", "--show-error", "--location",
            "--retry", "3", "--retry-all-errors", "--connect-timeout", "10",
            "--max-time", "40", full_url,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    if run.returncode:
        raise RuntimeError(f"Request failed: {url}: {run.stderr.strip()}")
    result = json.loads(run.stdout)
    if not isinstance(result, list):
        raise ValueError(f"Expected a list from {url}, received {result!r}")
    return result


def fetch_klines(kind: str, start_ms: int, end_ms: int) -> list:
    rows = []
    for window_start in range(start_ms, end_ms, 1000 * HOUR_MS):
        window_end = min(end_ms, window_start + 1000 * HOUR_MS) - 1
        rows.extend(
            fetch_json(
                ENDPOINTS[kind],
                {
                    "symbol": SYMBOL,
                    "interval": "1h",
                    "startTime": window_start,
                    "endTime": window_end,
                    "limit": 1000,
                },
            )
        )
    rows.sort(key=lambda row: int(row[0]))
    opens = [int(row[0]) for row in rows]
    expected = list(range(start_ms, end_ms, HOUR_MS))
    if opens != expected:
        missing = sorted(set(expected) - set(opens))
        extra = sorted(set(opens) - set(expected))
        raise ValueError(
            f"{kind} hourly coverage failed: {len(missing)} missing, "
            f"{len(extra)} extra, first missing={missing[:3]}"
        )
    return rows


def fetch_funding(start_ms: int, end_ms: int) -> list[dict]:
    rows: list[dict] = []
    cursor = start_ms
    while cursor < end_ms:
        batch = fetch_json(
            ENDPOINTS["funding"],
            {
                "symbol": SYMBOL,
                "startTime": cursor,
                "endTime": end_ms - 1,
                "limit": 1000,
            },
        )
        rows.extend(batch)
        if len(batch) < 1000:
            break
        next_cursor = max(int(row["fundingTime"]) for row in batch) + 1
        if next_cursor <= cursor:
            raise ValueError("Funding pagination did not advance")
        cursor = next_cursor
    by_time = {int(row["fundingTime"]): row for row in rows}
    return [by_time[time] for time in sorted(by_time)]


def save_json(path: Path, data: list) -> str:
    payload = (json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def save_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, help="UTC date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="exclusive UTC date YYYY-MM-DD")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start_ms, end_ms = day_ms(args.start), day_ms(args.end)
    if end_ms <= start_ms or (end_ms - start_ms) % HOUR_MS:
        parser.error("--end must follow --start on whole-hour boundaries")

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    raw = Path("data/raw")
    raw.mkdir(parents=True, exist_ok=True)
    spot = fetch_klines("spot", start_ms, end_ms)
    mark = fetch_klines("mark", start_ms, end_ms)
    funding = fetch_funding(start_ms, end_ms)
    hashes = {
        "spot": save_json(raw / f"spot_{args.start}_{args.end}.json", spot),
        "mark": save_json(raw / f"mark_{args.start}_{args.end}.json", mark),
        "funding": save_json(raw / f"funding_{args.start}_{args.end}.json", funding),
    }

    market_rows: list[list[str]] = []
    for spot_row, mark_row in zip(spot, mark, strict=True):
        open_ms = int(spot_row[0])
        if open_ms != int(mark_row[0]):
            raise ValueError(f"Spot/mark timestamp mismatch at {iso(open_ms)}")
        spot_px, mark_px = float(spot_row[4]), float(mark_row[4])
        if spot_px <= 0 or mark_px <= 0:
            raise ValueError(f"Nonpositive price at {iso(open_ms)}")
        market_rows.append(
            [iso(open_ms + HOUR_MS), f"{spot_px:.8f}", f"{mark_px:.8f}",
             f"{mark_px-spot_px:.8f}", f"{mark_px/spot_px-1:.12f}"]
        )
    save_csv(
        output / "market.csv",
        ["available_at_utc", "spot_close", "perp_mark_close", "spread_usdt_per_eth", "basis_relative"],
        market_rows,
    )

    funding_rows = []
    for row in funding:
        time_ms = int(row["fundingTime"])
        rate = float(row["fundingRate"])
        settlement_mark = float(row["markPrice"])
        if not (start_ms <= time_ms < end_ms) or settlement_mark <= 0:
            raise ValueError(f"Invalid funding row at {iso(time_ms)}")
        funding_rows.append(
            [iso(time_ms), f"{rate:.12f}", f"{settlement_mark:.8f}",
             f"{rate*settlement_mark:.10f}"]
        )
    save_csv(
        output / "funding.csv",
        ["settled_at_utc", "funding_rate", "mark_price_at_settlement", "short_payment_usdt_per_eth"],
        funding_rows,
    )
    manifest = {
        "symbol": SYMBOL,
        "start_utc": iso(start_ms),
        "end_exclusive_utc": iso(end_ms),
        "price_rows": len(market_rows),
        "funding_events": len(funding_rows),
        "sources": ENDPOINTS,
        "raw_sha256": hashes,
        "time_convention": "hourly close available at the following hour boundary",
        "funding_convention": "event time and markPrice returned in funding history",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Saved {len(market_rows)} hourly prices and {len(funding_rows)} "
        f"funding events to {output}"
    )


if __name__ == "__main__":
    main()

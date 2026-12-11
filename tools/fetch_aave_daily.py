"""Read the Aave V3 USDT index at UTC midnights between the holdout boundaries."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from basis.aave_index import DEFAULT_RPC, rpc, supply_index


BEACON = "https://ethereum-beacon-api.publicnode.com"
SECONDS_PER_SLOT = 12


def beacon_data(url: str) -> dict:
    with urlopen(url, timeout=15) as response:
        return json.load(response)["data"]


def snapshot(day: datetime, *, rpc_url: str, genesis: int) -> dict:
    cutoff = int(day.timestamp())
    first_slot = (cutoff - genesis) // SECONDS_PER_SLOT
    for attempt in range(3):
        try:
            for slot in range(first_slot, first_slot - 32, -1):
                try:
                    message = beacon_data(f"{BEACON}/eth/v1/beacon/blinded_blocks/{slot}")["message"]
                except HTTPError as error:
                    if error.code == 404:
                        continue  # Look back to the last slot with a block.
                    raise
                header = message["body"]["execution_payload_header"]
                chain_time = int(header["timestamp"])
                if int(message["slot"]) != slot or chain_time != genesis + slot * SECONDS_PER_SLOT:
                    raise ValueError(f"Beacon payload timestamp mismatch at slot {slot}")
                number = int(header["block_number"])
                index = supply_index(rpc_url, number)
                return {
                    "requested_utc": day.isoformat(), "block": number, "block_hash": header["block_hash"],
                    "block_utc": datetime.fromtimestamp(chain_time, timezone.utc).isoformat(),
                    "index_raw": str(index),
                }
            raise ValueError(f"No execution block close to {day.isoformat()}")
        except (URLError, TimeoutError, ValueError):
            if attempt == 2:
                raise
            sleep(1 + attempt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rpc", default=DEFAULT_RPC)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--endpoints", type=Path, default=Path("data/aave/aave_v3_ethereum_usdt_index.json"))
    parser.add_argument("--output", type=Path, default=Path("data/aave/aave_v3_ethereum_usdt_daily_index.csv"))
    args = parser.parse_args()
    if int(rpc(args.rpc, "eth_chainId"), 16) != 1:
        raise ValueError("An Ethereum Mainnet RPC is required")
    genesis = int(beacon_data(f"{BEACON}/eth/v1/beacon/genesis")["genesis_time"])
    endpoints = json.loads(args.endpoints.read_text(encoding="utf-8"))
    start, end = (datetime.fromisoformat(endpoints[key]["requested_utc"]) for key in ("start", "end"))
    first_day = start.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    last_day = end.replace(hour=0, minute=0, second=0, microsecond=0)
    days = [first_day + timedelta(days=i) for i in range((last_day - first_day).days)]

    rows = [endpoints["start"]]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        fetch = partial(snapshot, rpc_url=args.rpc, genesis=genesis)
        for i, row in enumerate(executor.map(fetch, days), start=1):
            rows.append(row)
            if i % 30 == 0:
                print(f"Read {i}/{len(days)} daily indices", flush=True)
    rows.append(endpoints["end"])
    if any(int(b["block"]) <= int(a["block"]) or int(b["index_raw"]) < int(a["index_raw"])
           for a, b in zip(rows, rows[1:])):
        raise ValueError("Aave blocks or indices are out of chronological order")
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} Aave index observations to {args.output}")


if __name__ == "__main__":
    main()

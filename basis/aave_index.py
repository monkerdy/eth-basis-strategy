"""Read the Aave V3 USDT supply index at the two holdout boundaries."""

import argparse
import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_RPC = "https://mainnet.gateway.tenderly.co"
AAVE_POOL = "0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2"
USDT = "0xdAC17F958D2ee523a2206206994597C13D831ec7"
# Keccak-256 selector for getReserveNormalizedIncome(address), followed by an ABI address word.
CALL_DATA = "0xd15e0053" + USDT[2:].lower().rjust(64, "0")


def rpc(url, method, *params):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
    request = Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=15) as response:
            message = json.load(response)
    except HTTPError as error:
        raise ValueError(f"{method}: RPC returned HTTP {error.code}") from None
    except (TimeoutError, URLError, json.JSONDecodeError):
        raise ValueError(f"{method}: RPC unreachable or returned invalid JSON") from None
    if "error" in message:
        error = message["error"]
        raise ValueError(f"{method}: JSON-RPC error {error.get('code')}: {error.get('message')}")
    if message.get("result") is None:
        raise ValueError(f"{method}: RPC returned no result")
    return message["result"]


def supply_index(url, block_number: int) -> int:
    raw = rpc(url, "eth_call", {"to": AAVE_POOL, "data": CALL_DATA}, hex(block_number))
    if not raw.startswith("0x") or len(raw) != 66 or int(raw, 16) < 10**27:
        raise ValueError(f"Invalid Aave supply index returned at block {block_number}")
    return int(raw, 16)


def index_at(url, requested_time, latest):
    cutoff = int(datetime.fromisoformat(requested_time).timestamp())
    if cutoff > int(latest["timestamp"], 16):
        raise ValueError(f"Latest block precedes the requested time {requested_time}")

    low, high = 0, int(latest["number"], 16)
    while low < high:
        middle = (low + high + 1) // 2
        block = rpc(url, "eth_getBlockByNumber", hex(middle), False)
        if int(block["timestamp"], 16) <= cutoff:
            low = middle
        else:
            high = middle - 1

    block = rpc(url, "eth_getBlockByNumber", hex(low), False)
    return {
        "requested_utc": requested_time,
        "block": low,
        "block_hash": block["hash"],
        "block_utc": datetime.fromtimestamp(int(block["timestamp"], 16), timezone.utc).isoformat(),
        "index_raw": str(supply_index(url, low)),
    }


def calculate(url, manifest):
    if int(rpc(url, "eth_chainId"), 16) != 1:
        raise ValueError("The RPC must be connected to Ethereum Mainnet (chain ID 1)")
    latest = rpc(url, "eth_getBlockByNumber", "latest", False)
    start = index_at(url, manifest["first_market_utc"], latest)
    end = index_at(url, manifest["last_observation_utc"], latest)
    if end["block"] <= start["block"] or int(end["index_raw"]) < int(start["index_raw"]):
        raise ValueError("Endpoint blocks or indices are out of order")
    growth = Decimal(end["index_raw"]) / Decimal(start["index_raw"])
    capital = Decimal(str(manifest["settings"]["capital_usdt"]))
    return {
        "chain_id": 1,
        "pool": AAVE_POOL,
        "asset": USDT,
        "start": start,
        "end": end,
        "return_percent": f"{100 * (growth - 1):.8f}",
        "final_nav_usdt": f"{capital * growth:.8f}",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rpc", default=DEFAULT_RPC, help="Ethereum Mainnet JSON-RPC URL")
    parser.add_argument("--manifest", type=Path, default=Path("results/holdout/holdout_manifest.json"))
    args = parser.parse_args()
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        print(json.dumps(calculate(args.rpc, manifest), indent=2))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Aave index: {error}\n")


if __name__ == "__main__":
    main()

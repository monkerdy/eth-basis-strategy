"""Calculate the opening position for each sample period."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .accounting import read_csv, timestamp


CALIBRATION_END = timestamp("2026-01-01T00:00:00Z")
HOLDOUT_END = timestamp("2026-09-01T00:00:00Z")


@dataclass(frozen=True)
class InitialAllocation:
    quantity: float
    margin: float
    cash: float
    opening_fees: float
    nav_after_open: float
    alpha_after_open: float


def allocate(
    *,
    capital: float,
    target: float,
    cash_share: float,
    spot_price: float,
    perp_mark: float,
    spot_fee: float,
    perp_fee: float,
    maintenance_rate: float,
) -> InitialAllocation:
    """Choose the initial ETH quantity so the collateral share is on target after fees."""
    values = (capital, target, cash_share, spot_price, perp_mark, spot_fee,
              perp_fee, maintenance_rate)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Allocation inputs must be finite")
    if capital <= 0 or spot_price <= 0 or perp_mark <= 0:
        raise ValueError("Capital and prices must be positive")
    if not 0 < target < 1 or not 0 <= cash_share < 1 - target:
        raise ValueError("Require 0 < target < 1 and 0 <= cash_share < 1 - target")
    if not 0 <= spot_fee < 1 or perp_fee < 0 or not 0 < maintenance_rate < 1:
        raise ValueError("Invalid fee or maintenance rate")

    cash = cash_share * capital
    spot_fee_per_notional = spot_fee / (1 - spot_fee)
    perp_fee_per_spot_notional = perp_fee * perp_mark / spot_price
    fee_per_spot_notional = spot_fee_per_notional + perp_fee_per_spot_notional
    denominator = 1 + perp_fee_per_spot_notional - target * fee_per_spot_notional
    spot_notional = ((1 - target) * capital - cash) / denominator
    quantity = spot_notional / spot_price
    margin = capital - cash - spot_notional
    spot_entry_fee = spot_notional * spot_fee_per_notional
    perp_entry_fee = quantity * perp_mark * perp_fee
    # Cash covers the extra ETH bought for the spot fee. The short pays its fee from margin.
    post_cash = cash - spot_entry_fee
    post_margin = margin - perp_entry_fee
    post_nav = capital - spot_entry_fee - perp_entry_fee
    if post_cash < 0:
        raise ValueError("Cash reserve cannot cover the spot entry fee")
    if post_margin <= maintenance_rate * quantity * perp_mark:
        raise ValueError("Initial position breaches maintenance after fees")
    alpha = post_margin / post_nav
    if not math.isclose(alpha, target, abs_tol=1e-12):
        raise ArithmeticError("Initial collateral share differs from target")
    return InitialAllocation(quantity, margin, cash, spot_entry_fee + perp_entry_fee,
                             post_nav, alpha)


def period(available_at: datetime) -> str:
    if available_at <= CALIBRATION_END:
        return "calibration"
    if available_at <= HOLDOUT_END:
        return "holdout"
    return "studied_pilot"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/history"))
    parser.add_argument("--capital", type=float, default=10_000.0)
    parser.add_argument("--target", type=float, default=0.165,
                        help="target collateral share after opening fees (defaults to %(default)s)")
    parser.add_argument("--cash-share", type=float, default=0.01)
    parser.add_argument("--spot-fee", type=float, default=0.0005)
    parser.add_argument("--perp-fee", type=float, default=0.0005)
    parser.add_argument("--maintenance-rate", type=float, default=0.02)
    args = parser.parse_args()
    market = read_csv(args.data_dir / "market.csv")
    if not market:
        raise ValueError("market.csv is empty")
    groups: dict[str, list[dict[str, str]]] = {
        "calibration": [], "holdout": [], "studied_pilot": []
    }
    for row in market:
        groups[period(timestamp(row["available_at_utc"]))].append(row)
    for name, rows in groups.items():
        if not rows:
            raise ValueError(f"No observations in {name}")
        opening = rows[0]
        position = allocate(
            capital=args.capital,
            target=args.target,
            cash_share=args.cash_share,
            spot_price=float(opening["spot_close"]),
            perp_mark=float(opening["perp_mark_close"]),
            spot_fee=args.spot_fee,
            perp_fee=args.perp_fee,
            maintenance_rate=args.maintenance_rate,
        )
        print(
            f"{name}: {len(rows)} bars, {rows[0]['available_at_utc']} to "
            f"{rows[-1]['available_at_utc']}; initial Q={position.quantity:.8f} ETH, "
            f"margin={position.margin:.2f} USDT, cash={position.cash:.2f} USDT, "
            f"post-fee alpha={position.alpha_after_open:.6f}"
        )


if __name__ == "__main__":
    main()

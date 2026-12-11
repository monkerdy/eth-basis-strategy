"""Check the cash flows of a fixed ETH pair up to the first maintenance margin breach."""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


def timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@dataclass
class Position:
    quantity: float
    spot_price: float
    perp_mark: float
    margin: float
    cash: float
    maintenance_rate: float
    funding_received: float = 0.0
    costs_paid: float = 0.0

    def __post_init__(self) -> None:
        if self.quantity <= 0 or self.spot_price <= 0 or self.perp_mark <= 0:
            raise ValueError("Position quantity and prices must be positive")
        if self.margin < 0 or self.cash < 0 or not 0 < self.maintenance_rate < 1:
            raise ValueError("Invalid margin, cash or maintenance rate")
        if self.breached:
            raise ValueError("Position breaches maintenance at entry")

    @property
    def nav(self) -> float:
        return self.quantity * self.spot_price + self.margin + self.cash

    @property
    def maintenance_required(self) -> float:
        return self.maintenance_rate * self.quantity * self.perp_mark

    @property
    def breached(self) -> bool:
        return self.margin <= self.maintenance_required

    def mark(self, *, spot: float | None = None, perp: float | None = None) -> None:
        if spot is not None:
            if spot <= 0:
                raise ValueError("Spot price must be positive")
            self.spot_price = spot
        if perp is not None:
            if perp <= 0:
                raise ValueError("Perp mark must be positive")
            # H = -quantity. The mark-to-market change stays on the perp account.
            self.margin -= self.quantity * (perp - self.perp_mark)
            self.perp_mark = perp

    def settle_funding(self, *, rate: float, settlement_mark: float) -> float:
        if not math.isclose(self.perp_mark, settlement_mark, abs_tol=1e-8):
            raise ValueError("Perp must be marked to the settlement price first")
        payment = self.quantity * settlement_mark * rate
        self.margin += payment
        self.funding_received += payment
        return payment

    def pay_cost(self, amount: float) -> None:
        if amount < 0 or amount > self.cash:
            raise ValueError("Cost must be nonnegative and covered by cash")
        self.cash -= amount
        self.costs_paid += amount


def run(
    data_dir: Path,
    *,
    until: datetime | None,
    quantity: float,
    initial_margin: float,
    initial_cash: float,
    maintenance_rate: float,
    entry_cost: float,
) -> tuple[Position, dict[str, float | int | str]]:
    market = read_csv(data_dir / "market.csv")
    funding = read_csv(data_dir / "funding.csv")
    if not market:
        raise ValueError("market.csv is empty")

    first = market[0]
    opened_at = timestamp(first["available_at_utc"])
    if until is not None and until <= opened_at:
        raise ValueError("--until must be after the first available market row")
    opening_spot = float(first["spot_close"])
    opening_mark = float(first["perp_mark_close"])
    position = Position(
        quantity=quantity,
        spot_price=opening_spot,
        perp_mark=opening_mark,
        margin=initial_margin,
        cash=initial_cash,
        maintenance_rate=maintenance_rate,
    )
    initial_nav = position.nav
    position.pay_cost(entry_cost)

    # Skip funding at entry. For later ties, process the hourly close before funding.
    events: list[tuple[datetime, int, dict[str, str]]] = []
    events.extend((timestamp(row["available_at_utc"]), 0, row) for row in market[1:])
    events.extend((timestamp(row["settled_at_utc"]), 1, row) for row in funding)
    events.sort(key=lambda item: (item[0], item[1]))

    funding_count = 0
    observed_at = opened_at
    liquidated_at: datetime | None = None
    for event_time, event_kind, row in events:
        if event_time <= opened_at or (until is not None and event_time > until):
            continue
        if event_kind == 0:
            position.mark(
                spot=float(row["spot_close"]),
                perp=float(row["perp_mark_close"]),
            )
        else:
            settlement_mark = float(row["mark_price_at_settlement"])
            rate = float(row["funding_rate"])
            stated_payment = float(row["short_payment_usdt_per_eth"])
            if not math.isclose(rate * settlement_mark, stated_payment, abs_tol=1e-8):
                raise ValueError(f"Funding amount differs from source at {event_time}")
            position.mark(perp=settlement_mark)
            position.settle_funding(rate=rate, settlement_mark=settlement_mark)
            funding_count += 1
        observed_at = event_time
        if position.breached:
            liquidated_at = event_time
            break

    spot_pnl = quantity * (position.spot_price - opening_spot)
    perp_pnl = -quantity * (position.perp_mark - opening_mark)
    explained_change = spot_pnl + perp_pnl + position.funding_received - position.costs_paid
    if not math.isclose(position.nav - initial_nav, explained_change, abs_tol=1e-7):
        raise ArithmeticError("Portfolio NAV does not equal the sum of cash flows")
    summary: dict[str, float | int | str] = {
        "opened_at_utc": opened_at.isoformat(),
        "observed_at_utc": observed_at.isoformat(),
        "initial_nav": initial_nav,
        "spot_pnl": spot_pnl,
        "perp_pnl": perp_pnl,
        "funding_received": position.funding_received,
        "costs_paid": position.costs_paid,
        "nav_change": position.nav - initial_nav,
        "final_nav": position.nav,
        "margin": position.margin,
        "maintenance_required": position.maintenance_required,
        "funding_events_while_open": funding_count,
        "maintenance_breach_at_utc": liquidated_at.isoformat() if liquidated_at else "none",
    }
    return position, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/history"))
    parser.add_argument("--until", type=timestamp, help="UTC timestamp, inclusive")
    parser.add_argument("--quantity", type=float, default=1.0)
    parser.add_argument("--initial-margin", type=float, default=500.0)
    parser.add_argument("--initial-cash", type=float, default=10.0)
    parser.add_argument("--maintenance-rate", type=float, default=0.02)
    parser.add_argument("--entry-cost", type=float, default=0.0)
    args = parser.parse_args()
    _, summary = run(
        args.data_dir,
        until=args.until,
        quantity=args.quantity,
        initial_margin=args.initial_margin,
        initial_cash=args.initial_cash,
        maintenance_rate=args.maintenance_rate,
        entry_cost=args.entry_cost,
    )
    for name, value in summary.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()

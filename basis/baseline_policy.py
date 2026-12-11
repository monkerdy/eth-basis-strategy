"""Calculate the trade size and fees for a collateral rebalance."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Band:
    lower: float
    target: float
    upper: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(x) for x in (self.lower, self.target, self.upper)):
            raise ValueError("Band values must be finite")
        if not 0 < self.lower < self.target < self.upper < 1:
            raise ValueError("Require 0 < lower < target < upper < 1")


@dataclass(frozen=True)
class Decision:
    action: Literal["reduce", "hold", "increase"]
    alpha_before: float
    quantity_change: float
    quantity_after: float
    margin_after: float
    alpha_after: float
    transfer_notional: float
    fees_paid: float


def decide(
    *,
    quantity: float,
    spot_price: float,
    perp_mark: float,
    margin: float,
    cash: float,
    maintenance_rate: float,
    band: Band,
    spot_fee: float = 0.0,
    perp_fee: float = 0.0,
    requested_action: Literal["reduce", "increase"] | None = None,
) -> Decision:
    """Size both legs to reach the target collateral share after fees, keeping cash fixed."""
    values = (quantity, spot_price, perp_mark, margin, cash, maintenance_rate,
              spot_fee, perp_fee)
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Position values must be finite")
    if quantity <= 0 or spot_price <= 0 or perp_mark <= 0:
        raise ValueError("Quantity and prices must be positive")
    if margin <= 0 or cash < 0 or not 0 < maintenance_rate < 1:
        raise ValueError("Invalid margin, cash or maintenance rate")
    if not 0 <= spot_fee < 1 or perp_fee < 0:
        raise ValueError("Require 0 <= spot_fee < 1 and perp_fee >= 0")
    if margin <= maintenance_rate * quantity * perp_mark:
        raise ValueError("Position has breached maintenance margin")

    nav = quantity * spot_price + margin + cash
    alpha = margin / nav
    if requested_action is None:
        if band.lower < alpha < band.upper:
            return Decision("hold", alpha, 0.0, quantity, margin, alpha, 0.0, 0.0)
        action: Literal["reduce", "increase"] = (
            "reduce" if alpha <= band.lower else "increase"
        )
    else:
        if requested_action not in ("reduce", "increase"):
            raise ValueError("Invalid requested action")
        if (requested_action == "increase" and alpha <= band.target) or (
            requested_action == "reduce" and alpha >= band.target
        ):
            return Decision("hold", alpha, 0.0, quantity, margin, alpha, 0.0, 0.0)
        action = requested_action
    if action == "increase":
        # The exchange deducts the spot fee in ETH, so the order must cover it.
        spot_spend_per_eth = spot_price / (1 - spot_fee)
        cost_per_eth = spot_spend_per_eth - spot_price + perp_fee * perp_mark
        denominator = spot_spend_per_eth + perp_fee * perp_mark - band.target * cost_per_eth
        if denominator <= 0:
            raise ValueError("Increase is infeasible at these fees")
        delta_q = (margin - band.target * nav) / denominator
        transfer_notional = delta_q * spot_spend_per_eth
        fees_paid = delta_q * cost_per_eth
        margin_after = margin - transfer_notional - delta_q * perp_fee * perp_mark
    else:
        spot_proceeds_per_eth = spot_price * (1 - spot_fee)
        cost_per_eth = spot_fee * spot_price + perp_fee * perp_mark
        denominator = spot_proceeds_per_eth - perp_fee * perp_mark + band.target * cost_per_eth
        if denominator <= 0:
            raise ValueError("Reduction is infeasible at these fees")
        sold = (band.target * nav - margin) / denominator
        delta_q = -sold
        transfer_notional = sold * spot_proceeds_per_eth
        fees_paid = sold * cost_per_eth
        margin_after = margin + transfer_notional - sold * perp_fee * perp_mark
    quantity_after = quantity + delta_q
    if quantity_after <= 0:
        raise ValueError("Target share requires closing or reversing the spot position")
    if margin_after <= maintenance_rate * quantity_after * perp_mark:
        raise ValueError("Target share would breach maintenance margin")
    nav_after = nav - fees_paid
    return Decision(
        action,
        alpha,
        delta_q,
        quantity_after,
        margin_after,
        margin_after / nav_after,
        transfer_notional,
        fees_paid,
    )

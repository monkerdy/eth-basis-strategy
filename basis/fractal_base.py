"""Rebalance the ETH pair when the collateral share reaches either limit."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from fractal.core.base import Action, ActionToTake, NamedEntity
from fractal.core.entities import SimplePerpEntity, SimpleSpotExchange

from .baseline_policy import Band, Decision, decide
from .fractal_pair import FixedPair, HoldParams


@dataclass
class BandParams(HoldParams):
    band: Band
    spot_fee: float = 0.0
    perp_fee: float = 0.0
    execution_lag_bars: int = 0
    trade_start_at: datetime | None = None


class BandPair(FixedPair):
    def __init__(self, *, params: BandParams) -> None:
        self.pending: tuple[datetime, str] | None = None
        self.cancelled_signals = 0
        self.signal_history: list[tuple[datetime, str]] = []
        self.executed_signals: list[tuple[datetime, datetime, str]] = []
        self.rebalances: list[tuple[datetime, Decision]] = []
        super().__init__(params=params)

    def set_up(self) -> None:
        if not 0 <= self._params.spot_fee < 1 or self._params.perp_fee < 0:
            raise ValueError("Invalid trading fee")
        if self._params.execution_lag_bars not in (0, 1):
            raise ValueError("Only zero- or one-bar execution lag is supported")
        self.register_entity(
            NamedEntity("SPOT", SimpleSpotExchange(trading_fee=self._params.spot_fee))
        )
        self.register_entity(
            NamedEntity(
                "PERP",
                SimplePerpEntity(
                    trading_fee=self._params.perp_fee,
                    max_leverage=1.0 / self._params.maintenance_rate,
                ),
            )
        )
        self._opened = False

    def allow_increase(self, choice: Decision) -> bool:
        """BASE accepts every valid increase. NEW checks the forecast first."""
        return True

    def predict(self) -> list[ActionToTake]:
        if not self._opened:
            self._opened = True
            spot = self.get_entity("SPOT")
            perp = self.get_entity("PERP")
            quantity = self._params.quantity
            spot_notional = quantity * spot.current_price
            buy_notional = spot_notional / (1 - self._params.spot_fee)
            spot_entry_fee = buy_notional - spot_notional
            perp_entry_fee = quantity * perp.global_state.mark_price * self._params.perp_fee
            if spot_entry_fee > self._params.cash:
                raise ValueError("Initial cash cannot cover the spot entry fee")
            if self._params.margin - perp_entry_fee <= (
                self._params.maintenance_rate * quantity * perp.global_state.mark_price
            ):
                raise ValueError("Initial margin cannot cover perp fee and maintenance")
            return [
                ActionToTake(
                    "SPOT",
                    Action("deposit", {"amount_in_notional": spot_notional + self._params.cash}),
                ),
                ActionToTake("SPOT", Action("buy", {"amount_in_notional": buy_notional})),
                ActionToTake(
                    "PERP", Action("deposit", {"amount_in_notional": self._params.margin})
                ),
                ActionToTake(
                    "PERP", Action("open_position", {"amount_in_product": -quantity})
                ),
            ]
        liquidation_actions = self._liquidation_actions()
        if liquidation_actions is not None:
            self.pending = None
            return liquidation_actions
        if not self._market_observation:
            return []

        assert self._current_time is not None
        if self.pending is not None:
            signal_time, pending_action = self.pending
            self.pending = None
            choice = self._choice(requested_action=pending_action)
            if choice.action != "hold":
                self.rebalances.append((self._current_time, choice))
                self.executed_signals.append((signal_time, self._current_time, pending_action))
                return self._actions_for(choice)
            self.cancelled_signals += 1

        if self._params.trade_start_at is not None and self._current_time < self._params.trade_start_at:
            return []
        choice = self._choice()
        if choice.action == "hold":
            return []
        if choice.action == "increase" and not self.allow_increase(choice):
            return []
        if self._params.execution_lag_bars == 1:
            self.pending = (self._current_time, choice.action)
            self.signal_history.append(self.pending)
            return []
        self.rebalances.append((self._current_time, choice))
        return self._actions_for(choice)

    def _choice(self, *, requested_action: str | None = None) -> Decision:
        spot = self.get_entity("SPOT")
        perp = self.get_entity("PERP")
        return decide(
            quantity=spot.internal_state.amount,
            spot_price=spot.current_price,
            perp_mark=perp.global_state.mark_price,
            margin=perp.balance,
            cash=spot.internal_state.cash,
            maintenance_rate=self._params.maintenance_rate,
            band=self._params.band,
            spot_fee=self._params.spot_fee,
            perp_fee=self._params.perp_fee,
            requested_action=requested_action,
        )

    def _actions_for(self, choice: Decision) -> list[ActionToTake]:
        spot = self.get_entity("SPOT")
        delta = choice.quantity_change
        if delta > 0:
            return self.transfer("PERP", "SPOT", choice.transfer_notional) + [
                ActionToTake(
                    "SPOT", Action("buy", {"amount_in_notional": choice.transfer_notional})
                ),
                ActionToTake("PERP", Action("open_position", {"amount_in_product": -delta})),
            ]
        return [
            ActionToTake("SPOT", Action("sell", {"amount_in_product": -delta})),
            ActionToTake("PERP", Action("open_position", {"amount_in_product": -delta})),
            *self.transfer("SPOT", "PERP", choice.transfer_notional),
        ]

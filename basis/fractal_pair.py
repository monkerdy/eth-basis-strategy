"""Shared market and funding observations, fixed pair, and liquidation handling."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from fractal.core.base import (
    Action,
    ActionToTake,
    BaseStrategy,
    BaseStrategyParams,
    NamedEntity,
    Observation,
)
from fractal.core.entities import (
    SimplePerpEntity,
    SimplePerpGlobalState,
    SimpleSpotExchange,
    SimpleSpotExchangeGlobalState,
)

from .accounting import read_csv, timestamp


class MarketObservation(Observation):
    def __init__(
        self,
        *,
        timestamp: datetime,
        states: dict,
        kind: Literal["market", "funding"],
    ) -> None:
        super().__init__(timestamp=timestamp, states=states)
        self.kind = kind


@dataclass
class HoldParams(BaseStrategyParams):
    quantity: float
    opening_spot: float
    margin: float
    cash: float
    maintenance_rate: float


class FixedPair(BaseStrategy[HoldParams]):
    def __init__(self, *args, **kwargs) -> None:
        self._current_time: datetime | None = None
        self._market_observation = False
        self.liquidation_at: datetime | None = None
        self.spot_exit_at: datetime | None = None
        super().__init__(*args, **kwargs)

    def set_up(self) -> None:
        self.register_entity(NamedEntity("SPOT", SimpleSpotExchange(trading_fee=0.0)))
        self.register_entity(
            NamedEntity(
                "PERP",
                SimplePerpEntity(
                    trading_fee=0.0,
                    max_leverage=1.0 / self._params.maintenance_rate,
                ),
            )
        )
        self._opened = False

    def step(self, observation: Observation) -> None:
        self._current_time = observation.timestamp
        self._market_observation = (
            isinstance(observation, MarketObservation) and observation.kind == "market"
        )
        super().step(observation)

    def _liquidation_actions(self) -> list[ActionToTake] | None:
        """Sell the ETH on the first market bar after the short is liquidated."""
        spot = self.get_entity("SPOT")
        perp = self.get_entity("PERP")
        if self.liquidation_at is None and perp.size == 0 and spot.internal_state.amount > 0:
            self.liquidation_at = self._current_time
        if self.liquidation_at is None:
            return None
        if (
            self.spot_exit_at is None
            and self._market_observation
            and self._current_time is not None
            and self._current_time > self.liquidation_at
        ):
            self.spot_exit_at = self._current_time
            return [
                ActionToTake(
                    "SPOT",
                    Action("sell", {"amount_in_product": spot.internal_state.amount}),
                )
            ]
        return []

    def predict(self) -> list[ActionToTake]:
        if self._opened:
            return self._liquidation_actions() or []
        self._opened = True
        spot_notional = self._params.quantity * self._params.opening_spot
        return [
            ActionToTake(
                "SPOT",
                Action("deposit", {"amount_in_notional": spot_notional + self._params.cash}),
            ),
            ActionToTake("SPOT", Action("buy", {"amount_in_notional": spot_notional})),
            ActionToTake(
                "PERP", Action("deposit", {"amount_in_notional": self._params.margin})
            ),
            ActionToTake(
                "PERP", Action("open_position", {"amount_in_product": -self._params.quantity})
            ),
        ]


def observations(
    data_dir: Path, until: datetime | None, *, start: datetime | None = None
) -> list[Observation]:
    market = read_csv(data_dir / "market.csv")
    funding = read_csv(data_dir / "funding.csv")
    market = [
        row for row in market
        if (start is None or timestamp(row["available_at_utc"]) >= start)
        and (until is None or timestamp(row["available_at_utc"]) <= until)
    ]
    if not market:
        raise ValueError("No market observations in the selected interval")
    opened_at = timestamp(market[0]["available_at_utc"])
    events: list[tuple[datetime, int, dict[str, str]]] = [
        (timestamp(row["available_at_utc"]), 0, row) for row in market
    ]
    events.extend((timestamp(row["settled_at_utc"]), 1, row) for row in funding)
    events.sort(key=lambda event: (event[0], event[1]))

    spot_close = float(market[0]["spot_close"])
    output: list[Observation] = []
    for event_time, kind, row in events:
        if event_time < opened_at or (until is not None and event_time > until):
            continue
        if kind == 0:
            spot_close = float(row["spot_close"])
            mark = float(row["perp_mark_close"])
            rate = 0.0
        else:
            if event_time == opened_at:
                continue  # Funding at entry belongs to the previous position.
            mark = float(row["mark_price_at_settlement"])
            rate = float(row["funding_rate"])
        output.append(
            MarketObservation(
                timestamp=event_time,
                kind="market" if kind == 0 else "funding",
                states={
                    "SPOT": SimpleSpotExchangeGlobalState(close=spot_close),
                    "PERP": SimplePerpGlobalState(mark_price=mark, funding_rate=rate),
                },
            )
        )
    return output

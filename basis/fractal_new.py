"""NEW uses the basis forecast and past funding payments to filter position increases."""

from __future__ import annotations

from datetime import datetime

from fractal.core.base import Observation

from .baseline_policy import Decision
from .basis_forecast import fit_ar1, forecast_ar1
from .fractal_base import BandPair, BandParams
from .fractal_pair import MarketObservation


class ForecastPair(BandPair):
    def __init__(
        self,
        *,
        window: int,
        horizon_hours: int,
        params: BandParams,
    ) -> None:
        if window < 3 or horizon_hours <= 0:
            raise ValueError("Require window >= 3 and horizon_hours > 0")
        self._window = window
        self._horizon_hours = horizon_hours
        self._basis_history: list[float] = []
        self._funding_history: list[float] = []
        self.increase_checks: list[tuple[datetime, str, float | None]] = []
        super().__init__(params=params)

    def step(self, observation: Observation) -> None:
        if not isinstance(observation, MarketObservation):
            raise TypeError("ForecastPair requires market observations with an event kind")
        if observation.kind == "market":
            spot = observation.states["SPOT"].close
            mark = observation.states["PERP"].mark_price
            self._basis_history.append(mark - spot)
        else:
            perp = observation.states["PERP"]
            self._funding_history.append(perp.mark_price * perp.funding_rate)
        super().step(observation)

    def allow_increase(self, choice: Decision) -> bool:
        assert self._current_time is not None
        if len(self._basis_history) < self._window or len(self._funding_history) < 2:
            self.increase_checks.append((self._current_time, "insufficient history", None))
            return False
        fitted = fit_ar1(self._basis_history, self._window)
        if fitted is None:
            self.increase_checks.append((self._current_time, "AR(1) condition failed", None))
            return False
        current_basis = self._basis_history[-1]
        forecast_basis = forecast_ar1(current_basis, fitted, self._horizon_hours)
        # Scale the mean settled payment from eight hours to the forecast horizon.
        funding_per_eth = (
            sum(self._funding_history) / len(self._funding_history)
            * self._horizon_hours / 8
        )
        score = choice.quantity_change * (
            funding_per_eth + current_basis - forecast_basis
        ) - choice.fees_paid
        accepted = score > 0
        self.increase_checks.append(
            (self._current_time, "accepted" if accepted else "nonpositive expected gain", score)
        )
        return accepted

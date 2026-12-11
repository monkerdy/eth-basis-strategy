"""Compare FIXED, BASE and NEW over the same period."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from fractal.core.base import Observation

from .accounting import read_csv, timestamp
from .baseline_policy import Band
from .experiment_setup import allocate, period
from .fractal_base import BandPair, BandParams
from .fractal_new import ForecastPair
from .fractal_pair import observations


MAINTENANCE_RATE = 0.02
EXECUTION_LAG_BARS = 1


@dataclass(frozen=True)
class ComparisonSample:
    market_times: list[datetime]
    observations: list[Observation]


@dataclass(frozen=True)
class RunMetrics:
    starting_nav_usdt: float | None
    final_nav_usdt: float
    net_return: float
    max_drawdown: float | None
    turnover_usdt: float
    fees_usdt: float
    signals: int
    rebalances: int
    cancelled_signals: int
    liquidation_at: datetime | None
    spot_exit_at: datetime | None


def load_sample(
    data_dir: Path,
    *,
    sample_period: str | None = None,
    start: datetime | None = None,
    until: datetime | None = None,
) -> ComparisonSample:
    market = read_csv(data_dir / "market.csv")
    times = [timestamp(row["available_at_utc"]) for row in market]
    if sample_period is not None:
        market_times = [time for time in times if period(time) == sample_period]
        if not market_times:
            raise ValueError(f"No market observations in period {sample_period}")
        # Funding settlements just after the last hourly close belong to this run.
        end = market_times[-1] + timedelta(hours=1, microseconds=-1)
    else:
        end = until or timestamp("2026-09-18T00:00:00Z")
        market_times = [time for time in times if (start is None or time >= start) and time <= end]
        if not market_times:
            raise ValueError("No market observations in the selected interval")
    observed = observations(data_dir, end, start=market_times[0])
    if [item.timestamp for item in observed if item.kind == "market"] != market_times:
        raise AssertionError("Market observations differ from the selected interval")
    return ComparisonSample(market_times, observed)


def make_band_params(
    sample: ComparisonSample,
    band: Band,
    *,
    warmup_bars: int,
    capital: float | None,
    cash_share: float,
    spot_fee: float,
    perp_fee: float,
) -> BandParams:
    if not 3 <= warmup_bars < len(sample.market_times):
        raise ValueError("Need at least warmup_bars + 1 market observations, with warmup_bars >= 3")
    opening = sample.observations[0]
    opening_spot = opening.states["SPOT"].close
    if capital is None:
        quantity, margin, cash = 1.0, 500.0, 10.0
    else:
        allocation = allocate(
            capital=capital,
            target=band.target,
            cash_share=cash_share,
            spot_price=opening_spot,
            perp_mark=opening.states["PERP"].mark_price,
            spot_fee=spot_fee,
            perp_fee=perp_fee,
            maintenance_rate=MAINTENANCE_RATE,
        )
        quantity, margin, cash = allocation.quantity, allocation.margin, allocation.cash
    return BandParams(
        quantity=quantity,
        opening_spot=opening_spot,
        margin=margin,
        cash=cash,
        maintenance_rate=MAINTENANCE_RATE,
        band=band,
        spot_fee=spot_fee,
        perp_fee=perp_fee,
        execution_lag_bars=EXECUTION_LAG_BARS,
        trade_start_at=sample.market_times[warmup_bars - 1],
    )


def nav_series(result) -> list[float]:
    return [sum(balances.values()) for balances in result.balances]


def max_drawdown(values: list[float]) -> float:
    peak = values[0]
    largest = 0.0
    for value in values:
        peak = max(peak, value)
        largest = max(largest, 1 - value / peak)
    return largest


class StaticPair(BandPair):
    """FIXED follows the same entry and liquidation rules as BASE and never rebalances."""

    def predict(self):
        if not self._opened:
            return super().predict()
        return self._liquidation_actions() or []


def check_run(strategy, result, market_times: list[datetime], target: float) -> None:
    for states in result.internal_states:
        spot_qty, perp_qty = states["SPOT"].amount, states["PERP"].size
        if perp_qty != 0 and not math.isclose(spot_qty, -perp_qty, abs_tol=1e-10):
            raise AssertionError("Spot and perp quantities are not hedged")
        if perp_qty == 0 and strategy.liquidation_at is None:
            raise AssertionError("Perp position disappeared without recorded liquidation")
    if strategy.liquidation_at is not None:
        next_market = next((t for t in market_times if t > strategy.liquidation_at), None)
        if next_market is None:
            raise ValueError("Liquidation has no later market observation for the spot exit")
        if strategy.spot_exit_at != next_market:
            raise AssertionError("Spot was not sold on the next market observation")
    market_indices = {time: index for index, time in enumerate(market_times)}
    for signal_time, execution_time, _ in strategy.executed_signals:
        index = market_indices[signal_time]
        if index + 1 >= len(market_times) or execution_time != market_times[index + 1]:
            raise AssertionError("A signal was not executed on the next market observation")
    result_indices = {time: index for index, time in reversed(list(enumerate(result.timestamps)))}
    for execution_time, _ in strategy.rebalances:
        index = result_indices[execution_time]
        balances = result.balances[index]
        alpha_after = balances["PERP"] / sum(balances.values())
        if not math.isclose(alpha_after, target, abs_tol=1e-10):
            raise AssertionError("Rebalance did not restore the target collateral share")


def run_strategy(
    strategy: BandPair,
    sample: ComparisonSample,
    *,
    params: BandParams,
    initial_capital: float,
) -> RunMetrics:
    result = strategy.run(sample.observations)
    return summarize_run(strategy, result, sample, params=params, initial_capital=initial_capital)


def summarize_run(strategy, result, sample, *, params, initial_capital) -> RunMetrics:
    check_run(strategy, result, sample.market_times, params.band.target)
    values = nav_series(result)
    records = result.execution_records or []
    return RunMetrics(
        starting_nav_usdt=values[result.timestamps.index(params.trade_start_at)],
        final_nav_usdt=values[-1],
        net_return=values[-1] / initial_capital - 1,
        max_drawdown=max_drawdown(values),
        turnover_usdt=sum(record.traded_notional for record in records),
        fees_usdt=sum(record.fee_paid for record in records),
        signals=len(strategy.signal_history),
        rebalances=len(strategy.rebalances),
        cancelled_signals=strategy.cancelled_signals,
        liquidation_at=strategy.liquidation_at,
        spot_exit_at=strategy.spot_exit_at,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        help="defaults to data/history")
    parser.add_argument("--period", choices=("calibration", "holdout", "studied_pilot"),
                        help="select one independent interval from data/history")
    parser.add_argument("--start", type=timestamp,
                        help="first included market observation (UTC, inclusive)")
    parser.add_argument("--until", type=timestamp,
                        help="last included event (UTC, inclusive)")
    parser.add_argument("--lower", type=float, required=True)
    parser.add_argument("--target", type=float, required=True)
    parser.add_argument("--upper", type=float, required=True)
    parser.add_argument("--spot-fee", type=float, default=0.0)
    parser.add_argument("--perp-fee", type=float, default=0.0)
    parser.add_argument("--window", type=int, default=24)
    parser.add_argument("--warmup-bars", type=int,
                        help="first market bar eligible for signals, counted from 1; defaults to --window")
    parser.add_argument("--horizon-hours", type=int, default=8)
    parser.add_argument("--capital", type=float,
                        help="initial capital in USDT before fees. With --period the default is "
                             "10,000 USDT. Otherwise the default position is 1 ETH.")
    parser.add_argument("--cash-share", type=float, default=0.01)
    args = parser.parse_args()

    if args.period is not None and (args.start is not None or args.until is not None):
        parser.error("--period cannot be combined with --start or --until")
    warmup = args.window if args.warmup_bars is None else args.warmup_bars
    if not 3 <= args.window <= warmup:
        parser.error("Require 3 <= --window <= --warmup-bars")
    data_dir = args.data_dir or Path("data/history")
    sample = load_sample(data_dir, sample_period=args.period, start=args.start, until=args.until)
    band = Band(args.lower, args.target, args.upper)
    capital = args.capital if args.capital is not None else (10_000.0 if args.period else None)
    params = make_band_params(
        sample, band, warmup_bars=warmup, capital=capital, cash_share=args.cash_share,
        spot_fee=args.spot_fee, perp_fee=args.perp_fee,
    )
    initial_capital = capital if capital is not None else (
        params.quantity * params.opening_spot + params.margin + params.cash
    )
    fixed, base, new = (
        run_strategy(strategy, sample, params=params, initial_capital=initial_capital)
        for strategy in (
            StaticPair(params=params),
            BandPair(params=params),
            ForecastPair(window=args.window, horizon_hours=args.horizon_hours, params=params),
        )
    )
    if not all(math.isclose(fixed.starting_nav_usdt, run.starting_nav_usdt, abs_tol=1e-8)
               for run in (base, new)):
        raise AssertionError("Strategies do not have the same capital at trading start")
    market_times = sample.market_times
    print(f"Period: {args.period or 'custom/pilot'}")
    print(f"Market observations: {len(market_times)}, "
          f"{market_times[0].isoformat()} to {market_times[-1].isoformat()}")
    print(f"Initial pair: Q={params.quantity:.8f} ETH, margin={params.margin:.2f} USDT, "
          f"cash={params.cash:.2f} USDT, pre-fee capital={capital if capital is not None else 'pilot'}")
    print(f"Trading starts: {params.trade_start_at.isoformat()}")
    print(f"Shared starting NAV: {base.starting_nav_usdt:.8f} USDT")
    for name, run in (("FIXED", fixed), ("BASE", base), ("NEW", new)):
        print(
            f"{name}: final NAV={run.final_nav_usdt:.8f}, "
            f"return={100 * run.net_return:+.4f}%, max drawdown={100 * run.max_drawdown:.4f}%, "
            f"rebalances={run.rebalances}, total fees={run.fees_usdt:.6f} USDT, "
            f"cancelled signals={run.cancelled_signals}, liquidation={run.liquidation_at or 'none'}, "
            f"spot exit={run.spot_exit_at or 'none'}"
        )
    print(f"BASE - FIXED final NAV: {base.final_nav_usdt - fixed.final_nav_usdt:+.8f} USDT")
    print(f"NEW - BASE final NAV: {new.final_nav_usdt - base.final_nav_usdt:+.8f} USDT")


if __name__ == "__main__":
    main()

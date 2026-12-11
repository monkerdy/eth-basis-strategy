"""Select the shared collateral band and AR(1) settings on calibration data."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

from .baseline_policy import Band
from .compare_strategies import (
    EXECUTION_LAG_BARS,
    MAINTENANCE_RATE,
    RunMetrics,
    StaticPair,
    load_sample,
    make_band_params,
    run_strategy,
)
from .fractal_base import BandPair
from .fractal_new import ForecastPair


TARGETS = (0.12, 0.165, 0.183, 0.22, 0.26)
LOWER_WIDTHS = (0.015, 0.03, 0.06)
UPPER_WIDTHS = (0.01, 0.025, 0.05)
REFERENCE_LOWER, REFERENCE_TARGET = 0.053, 0.183
FORECAST_WINDOWS = (24, 48, 72)
FORECAST_HORIZONS = (8, 24)
WARMUP_BARS = max(FORECAST_WINDOWS)
MAX_DRAWDOWN = 0.05
CAPITAL = 10_000.0
CASH_SHARE = 0.01
SPOT_FEE = 0.0005
PERP_FEE = 0.0005


@dataclass(frozen=True)
class Trial:
    strategy: str
    band: Band
    metrics: RunMetrics
    window_hours: int | None = None
    horizon_hours: int | None = None
    increase_checks: int = 0
    accepted_increases: int = 0

    @property
    def eligible(self) -> bool:
        return self.metrics.liquidation_at is None and self.metrics.max_drawdown <= MAX_DRAWDOWN

    def row(self) -> dict:
        metrics = asdict(self.metrics)
        for field in ("liquidation_at", "spot_exit_at"):
            if metrics[field] is not None:
                metrics[field] = metrics[field].isoformat()
        return {
            "strategy": self.strategy,
            **asdict(self.band),
            "window_hours": self.window_hours,
            "horizon_hours": self.horizon_hours,
            "eligible": self.eligible,
            "net_pnl_usdt": self.metrics.final_nav_usdt - CAPITAL,
            **metrics,
            "increase_checks": self.increase_checks,
            "accepted_increases": self.accepted_increases,
        }


def best_trial(trials: list[Trial]) -> Trial:
    eligible = [trial for trial in trials if trial.eligible]
    if not eligible:
        raise ValueError(f"No {trials[0].strategy} trial meets the liquidation and drawdown limits")
    return min(eligible, key=lambda trial: (
        -trial.metrics.final_nav_usdt, trial.metrics.max_drawdown, trial.metrics.turnover_usdt,
        trial.window_hours or 0, trial.horizon_hours or 0,
    ))


def calibrate(data_dir: Path, output_dir: Path) -> None:
    sample = load_sample(data_dir, sample_period="calibration")
    bands = [
        Band(round(target - lower_width, 3), target, round(target + upper_width, 3))
        for target, lower_width, upper_width in product(TARGETS, LOWER_WIDTHS, UPPER_WIDTHS)
    ]
    bands += [
        Band(REFERENCE_LOWER, REFERENCE_TARGET, round(REFERENCE_TARGET + width, 3))
        for width in UPPER_WIDTHS
    ]

    def params_for(band: Band):
        return make_band_params(
            sample, band, warmup_bars=WARMUP_BARS, capital=CAPITAL,
            cash_share=CASH_SHARE, spot_fee=SPOT_FEE, perp_fee=PERP_FEE,
        )

    base_trials = []
    for band in bands:
        params = params_for(band)
        metrics = run_strategy(BandPair(params=params), sample, params=params, initial_capital=CAPITAL)
        base_trials.append(Trial("BASE", band, metrics))
        if len(base_trials) % 12 == 0:
            print(f"BASE bands completed: {len(base_trials)}/{len(bands)}", flush=True)

    base = best_trial(base_trials)
    print(f"Selected BASE band: {base.band}", flush=True)
    params = params_for(base.band)
    new_trials = []
    for window, horizon in product(FORECAST_WINDOWS, FORECAST_HORIZONS):
        strategy = ForecastPair(window=window, horizon_hours=horizon, params=params)
        metrics = run_strategy(strategy, sample, params=params, initial_capital=CAPITAL)
        checks = Counter(reason for _, reason, _ in strategy.increase_checks)
        new_trials.append(Trial(
            "NEW", base.band, metrics, window, horizon,
            increase_checks=checks.total(), accepted_increases=checks["accepted"],
        ))

    fixed_metrics = run_strategy(StaticPair(params=params), sample, params=params, initial_capital=CAPITAL)
    fixed = Trial("FIXED", base.band, fixed_metrics)
    if not all(math.isclose(
        trial.metrics.starting_nav_usdt, base.metrics.starting_nav_usdt,
        rel_tol=0, abs_tol=1e-8,
    ) for trial in [fixed, *new_trials]):
        raise AssertionError("Strategies do not have the same capital at trading start")
    new = best_trial(new_trials)

    config = {
        "calibration_sample": {
            "first_market_utc": sample.market_times[0].isoformat(),
            "last_market_utc": sample.market_times[-1].isoformat(),
            "signals_allowed_from_utc": sample.market_times[WARMUP_BARS - 1].isoformat(),
            "market_bars": len(sample.market_times),
            "funding_events": len(sample.observations) - len(sample.market_times),
        },
        "settings": {
            "band": asdict(base.band),
            "window_hours": new.window_hours,
            "horizon_hours": new.horizon_hours,
            "warmup_bars": WARMUP_BARS,
            "capital_usdt": CAPITAL,
            "cash_share": CASH_SHARE,
            "spot_fee": SPOT_FEE,
            "perp_fee": PERP_FEE,
            "maintenance_rate": MAINTENANCE_RATE,
            "execution_lag_bars": EXECUTION_LAG_BARS,
        },
        "selection_rule": {
            "exclude_liquidations": True,
            "max_drawdown": MAX_DRAWDOWN,
            "ranking": [
                "highest_final_nav_usdt", "lowest_max_drawdown", "lowest_turnover_usdt",
                "shortest_forecast_window", "shortest_forecast_horizon",
            ],
        },
        "calibration_results": [trial.row() for trial in (fixed, base, new)],
        "comparison_flags": [
            "--lower", str(base.band.lower), "--target", str(base.band.target),
            "--upper", str(base.band.upper), "--window", str(new.window_hours),
            "--horizon-hours", str(new.horizon_hours), "--warmup-bars", str(WARMUP_BARS),
            "--capital", str(CAPITAL), "--cash-share", str(CASH_SHARE),
            "--spot-fee", str(SPOT_FEE), "--perp-fee", str(PERP_FEE),
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [trial.row() for trial in [*base_trials, *new_trials, fixed]]
    with (output_dir / "strategy_trials.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "strategy_config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(f"Selected NEW forecast: {new.window_hours}h window, {new.horizon_hours}h horizon")
    print(f"Saved {len(rows)} trials and the selected configuration to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/history"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/calibration"))
    args = parser.parse_args()
    calibrate(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()

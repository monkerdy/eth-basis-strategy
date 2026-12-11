"""Evaluate the saved configuration and a USDT lending benchmark on holdout."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

from .accounting import timestamp
from .baseline_policy import Band
from .compare_strategies import (
    EXECUTION_LAG_BARS,
    MAINTENANCE_RATE,
    RunMetrics,
    StaticPair,
    load_sample,
    make_band_params,
    max_drawdown,
    nav_series,
    summarize_run,
)
from .aave_index import AAVE_POOL, USDT
from .fractal_base import BandPair
from .fractal_new import ForecastPair


BENCHMARK_SOURCE = "https://aavescan.com/ethereum-v3/usdt"
SECONDS_PER_YEAR = 365 * 24 * 60 * 60


def read_monthly_apr(path: Path) -> dict[datetime, float]:
    rates = {}
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            month = timestamp(row["snapshot_utc"])
            rate = float(row["supply_apr_percent"]) / 100
            if month != month.replace(day=1, hour=0, minute=0, second=0, microsecond=0):
                raise ValueError(f"APR snapshot must be at the start of the month: {month}")
            if month in rates or not math.isfinite(rate) or rate < 0:
                raise ValueError(f"Duplicate snapshot or invalid supply APR: {month}")
            rates[month] = rate
    return rates


def lending_nav(times: list[datetime], rates: dict[datetime, float], capital: float) -> list[float]:
    """Accrue the start-of-month APR over elapsed UTC time using ACT/365."""
    values = [capital]
    log_growth = 0.0
    for previous, end in zip(times, times[1:]):
        if end < previous:
            raise ValueError("Observations must be in chronological order")
        while previous < end:
            month = previous.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
            if month not in rates:
                raise ValueError(f"Missing supply APR for {month.date()}")
            next_month = month.replace(year=month.year + month.month // 12, month=month.month % 12 + 1)
            boundary = min(end, next_month)
            log_growth += rates[month] * (boundary - previous).total_seconds() / SECONDS_PER_YEAR
            previous = boundary
        values.append(capital * math.exp(log_growth))
    return values


def lending_index_endpoints(path: Path, times: list[datetime], capital: float) -> tuple[float, dict]:
    raw = path.read_bytes()
    record = json.loads(raw)
    if record["chain_id"] != 1 or record["pool"].lower() != AAVE_POOL.lower() or record["asset"].lower() != USDT.lower():
        raise ValueError("Lending index must use Aave V3 Ethereum and the USDT reserve")
    start, end = record["start"], record["end"]
    for snapshot, expected in zip((start, end), (times[0], times[-1])):
        if timestamp(snapshot["requested_utc"]) != expected or timestamp(snapshot["block_utc"]) > expected:
            raise ValueError(f"Lending index snapshot does not match holdout boundary {expected}")
    start_index, end_index = Decimal(start["index_raw"]), Decimal(end["index_raw"])
    if not start_index.is_finite() or not end_index.is_finite() or not 0 < start_index <= end_index:
        raise ValueError("Lending indices must be positive and nondecreasing")
    if int(start["block"]) >= int(end["block"]):
        raise ValueError("Lending index blocks must be in chronological order")
    return float(Decimal(str(capital)) * end_index / start_index), {
        "lending_source": record.get("source_rpc", "Aave V3 Ethereum Pool"),
        "lending_index_sha256": hashlib.sha256(raw).hexdigest(),
        "lending_index_blocks": [start["block"], end["block"]],
        "lending_method": "USDT supply NAV from the Aave V3 normalized income index ratio at the holdout boundaries; incentives, gas and transaction costs excluded.",
    }


def pair_strategies(sample, settings):
    if settings["maintenance_rate"] != MAINTENANCE_RATE or settings["execution_lag_bars"] != EXECUTION_LAG_BARS:
        raise ValueError("Current execution rules differ from the frozen configuration")
    if not 3 <= settings["window_hours"] <= settings["warmup_bars"]:
        raise ValueError("The forecast window must fit in the frozen warm-up interval")
    params = make_band_params(
        sample, Band(**settings["band"]), warmup_bars=settings["warmup_bars"],
        capital=settings["capital_usdt"], cash_share=settings["cash_share"],
        spot_fee=settings["spot_fee"], perp_fee=settings["perp_fee"],
    )
    return params, {
        "FIXED": StaticPair(params=params),
        "BASE": BandPair(params=params),
        "NEW": ForecastPair(window=settings["window_hours"], horizon_hours=settings["horizon_hours"], params=params),
    }


def evaluate(
    config_path: Path,
    data_dir: Path,
    apr_path: Path,
    output_dir: Path,
    *,
    lending_index_path: Path | None = None,
) -> None:
    config_bytes = config_path.read_bytes()
    frozen = json.loads(config_bytes)
    settings = frozen["settings"]
    sample = load_sample(data_dir, sample_period="holdout")
    times = [observation.timestamp for observation in sample.observations]
    capital = settings["capital_usdt"]
    nav = {}
    params, strategies = pair_strategies(sample, settings)
    forecast = strategies["NEW"]
    runs = {}
    for name, strategy in strategies.items():
        result = strategy.run(sample.observations)
        if result.timestamps != times:
            raise AssertionError(f"The {name} NAV timeline differs from the holdout observations")
        nav[name] = nav_series(result)
        runs[name] = summarize_run(strategy, result, sample, params=params, initial_capital=capital)

    if not all(math.isclose(
        run.starting_nav_usdt, runs["BASE"].starting_nav_usdt, rel_tol=0, abs_tol=1e-8,
    ) for run in runs.values()):
        raise AssertionError("Pair strategies do not have the same NAV at the start of signals")

    if lending_index_path is None:
        estimated_nav = lending_nav(times, read_monthly_apr(apr_path), capital)
        nav["LEND"] = estimated_nav
        lend_final = estimated_nav[-1]
        lend_starting_nav = estimated_nav[times.index(params.trade_start_at)]
        lend_drawdown = max_drawdown(estimated_nav)
        lending_metadata = {
            "lending_source": BENCHMARK_SOURCE,
            "lending_rate_sha256": hashlib.sha256(apr_path.read_bytes()).hexdigest(),
            "lending_method": "Start-of-month historical USDT supply APR, piecewise constant, continuous compounding ACT/365; incentives, gas and transaction costs excluded.",
        }
    else:
        lend_final, lending_metadata = lending_index_endpoints(lending_index_path, times, capital)
        nav["LEND"] = [capital, *([None] * (len(times) - 2)), lend_final]
        lend_starting_nav = lend_drawdown = None
    runs["LEND"] = RunMetrics(
        starting_nav_usdt=lend_starting_nav,
        final_nav_usdt=lend_final, net_return=lend_final / capital - 1,
        max_drawdown=lend_drawdown, turnover_usdt=0.0, fees_usdt=0.0,
        signals=0, rebalances=0, cancelled_signals=0, liquidation_at=None, spot_exit_at=None,
    )
    rows = [
        {"strategy": name, "initial_capital_usdt": capital,
         "net_pnl_usdt": run.final_nav_usdt - capital, **asdict(run)}
        for name, run in runs.items()
    ]
    manifest = {
        "sample_period": "holdout",
        "first_market_utc": sample.market_times[0].isoformat(),
        "last_market_utc": sample.market_times[-1].isoformat(),
        "last_observation_utc": times[-1].isoformat(),
        "signals_allowed_from_utc": params.trade_start_at.isoformat(),
        "market_bars": len(sample.market_times),
        "funding_events_in_sample": len(times) - len(sample.market_times),
        "python": platform.python_version(),
        "dependencies": {package: version(package) for package in ("fractal-defi", "numpy", "pandas", "loguru")},
        "calibration_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "comparison_flags": frozen["comparison_flags"],
        "settings": settings,
        **lending_metadata,
        "new_upper_band_checks": dict(sorted(Counter(reason for _, reason, _ in forecast.increase_checks).items())),
        "new_executed_increases": sum(action == "increase" for _, _, action in forecast.executed_signals),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "holdout_summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "holdout_nav.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("timestamp_utc", "kind", *runs))
        for observation, *values in zip(sample.observations, *(nav[name] for name in runs), strict=True):
            writer.writerow((observation.timestamp.isoformat(), observation.kind, *values))
    (output_dir / "holdout_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    for name, run in runs.items():
        print(f"{name}: NAV {run.final_nav_usdt:.2f} USDT, return {run.net_return:.4%}")
    print(f"Saved holdout summary and NAV trajectories to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("results/calibration/strategy_config.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/history"))
    lending = parser.add_mutually_exclusive_group()
    lending.add_argument("--lending-index", type=Path, help="Aave index JSON for the holdout boundaries")
    lending.add_argument("--apr", type=Path, help="use historical monthly APR snapshots instead of the Aave index")
    parser.add_argument("--output-dir", type=Path, default=Path("results/holdout"))
    args = parser.parse_args()
    aave_dir = Path("data/aave")
    index_path = args.lending_index or aave_dir / "aave_v3_ethereum_usdt_index.json"
    evaluate(
        args.config, args.data_dir, args.apr or aave_dir / "aave_v3_ethereum_usdt_apr.csv",
        args.output_dir, lending_index_path=index_path if args.apr is None else None,
    )


if __name__ == "__main__":
    main()

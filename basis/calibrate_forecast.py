"""Audit the calibration sample and evaluate rolling AR(1) basis forecasts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import fmean

from .accounting import timestamp
from .basis_forecast import fit_ar1, forecast_ar1
from .experiment_setup import CALIBRATION_END


HOUR = timedelta(hours=1)
FUNDING_INTERVAL = 8 * HOUR
WINDOWS = (24, 48, 72, 168)
HORIZONS = (8, 24)


def read_market(path: Path, start: datetime) -> tuple[list[datetime], list[float]]:
    times, basis = [], []
    expected = start + HOUR
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            time = timestamp(row["available_at_utc"])
            if time > CALIBRATION_END:
                break
            if time != expected:
                raise ValueError(f"Expected hourly close {expected}, found {time}")
            spot, mark = float(row["spot_close"]), float(row["perp_mark_close"])
            if not all(math.isfinite(price) and price > 0 for price in (spot, mark)):
                raise ValueError(f"Invalid spot or perpetual price at {time}")
            spread = mark - spot
            if not math.isclose(spread, float(row["spread_usdt_per_eth"]), rel_tol=0, abs_tol=1e-8):
                raise ValueError(f"Dollar basis does not match prices at {time}")
            if not math.isclose(mark / spot - 1, float(row["basis_relative"]), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Relative basis does not match prices at {time}")
            times.append(time)
            basis.append(spread)
            expected += HOUR
    if not times or times[-1] != CALIBRATION_END:
        raise ValueError(f"Market data end before {CALIBRATION_END}")
    return times, basis


def audit_funding(path: Path, start: datetime, opened_at: datetime) -> dict:
    expected = start
    settlements = []
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            time = timestamp(row["settled_at_utc"])
            if time >= CALIBRATION_END + HOUR:
                break
            if time.replace(minute=0, second=0, microsecond=0) != expected:
                raise ValueError(f"Expected funding in hour {expected}, found {time}")
            rate, mark = float(row["funding_rate"]), float(row["mark_price_at_settlement"])
            if not math.isfinite(rate) or not math.isfinite(mark) or mark <= 0:
                raise ValueError(f"Invalid rate or settlement mark at {time}")
            payment = float(row["short_payment_usdt_per_eth"])
            if not math.isclose(rate * mark, payment, rel_tol=0, abs_tol=1e-10):
                raise ValueError(f"Funding cash flow does not match rate and mark at {time}")
            if time > opened_at:
                settlements.append(time)
            expected += FUNDING_INTERVAL
    if expected <= CALIBRATION_END or not settlements:
        raise ValueError(f"Funding data end before {CALIBRATION_END}")
    return {
        "funding_events_while_invested": len(settlements),
        "first_funding_at_utc": settlements[0].isoformat(),
        "last_funding_at_utc": settlements[-1].isoformat(),
    }


def error_metrics(errors: list[tuple[float, float | None]]) -> dict:
    covered = [(naive, model) for naive, model in errors if model is not None]
    return {
        "forecast_origins": len(errors),
        "valid_ar1_fits": len(covered),
        "coverage": len(covered) / len(errors),
        "persistence_mae": fmean(naive for naive, _ in errors),
        "persistence_mae_on_valid_fits": fmean(naive for naive, _ in covered) if covered else None,
        "ar1_mae_on_valid_fits": fmean(model for _, model in covered) if covered else None,
        "mae_with_persistence_fallback": fmean(
            naive if model is None else model for naive, model in errors
        ),
    }


def evaluate(times: list[datetime], basis: list[float]) -> list[dict]:
    first_origin = max(WINDOWS) - 1
    if len(basis) <= first_origin + max(HORIZONS):
        raise ValueError("Not enough calibration observations for all windows and horizons")
    results = []
    for window in WINDOWS:
        fits = [fit_ar1(basis[t - window + 1 : t + 1], window) for t in range(first_origin, len(basis))]
        for horizon in HORIZONS:
            errors = []
            by_year = defaultdict(list)
            for t in range(first_origin, len(basis) - horizon):
                observed = basis[t + horizon]
                naive_error = abs(observed - basis[t])
                fit = fits[t - first_origin]
                model_error = None if fit is None else abs(observed - forecast_ar1(basis[t], fit, horizon))
                pair = (naive_error, model_error)
                errors.append(pair)
                by_year[times[t].year].append(pair)
            results.append({
                "window_hours": window,
                "horizon_hours": horizon,
                "overall": error_metrics(errors),
                "by_forecast_origin_year": {year: error_metrics(rows) for year, rows in by_year.items()},
            })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/history"))
    parser.add_argument("--output", type=Path, default=Path("results/calibration/forecast_diagnostics.json"))
    args = parser.parse_args()
    with (args.data_dir / "manifest.json").open(encoding="utf-8") as file:
        start = timestamp(json.load(file)["start_utc"])
    times, basis = read_market(args.data_dir / "market.csv", start)
    funding = audit_funding(args.data_dir / "funding.csv", start, times[0])
    report = {
        "first_close_at_utc": times[0].isoformat(),
        "last_close_at_utc": times[-1].isoformat(),
        "market_observations": len(times),
        **funding,
        "error_unit": "USDT/ETH",
        "forecasts": evaluate(times, basis),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Audited {len(times)} hourly closes and {funding['funding_events_while_invested']} funding events")
    print(f"Saved {len(report['forecasts'])} forecast comparisons to {args.output}")


if __name__ == "__main__":
    main()

"""Reconcile holdout PnL, compare trading decisions, and plot NAV."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

from .accounting import read_csv, timestamp
from .compare_strategies import load_sample, max_drawdown, nav_series
from .evaluate_holdout import pair_strategies


def pair_attribution(observations, result, values, capital, liquidation_at):
    fees = defaultdict(float)
    for record in result.execution_records or []:
        fees[record.timestamp] += record.fee_paid

    if not math.isclose(capital - fees[observations[0].timestamp], values[0], rel_tol=0, abs_tol=1e-8):
        raise AssertionError("Opening NAV does not reconcile with the entry fees")
    basis_pnl, funding_pnl, size_seconds = [], [], []
    liquidation_pnl = 0.0
    for i, observation in enumerate(observations[1:], 1):
        previous = observations[i - 1]
        previous_state = result.internal_states[i - 1]
        spot_qty, perp_size = previous_state["SPOT"].amount, previous_state["PERP"].size
        spot, perp = observation.states["SPOT"], observation.states["PERP"]
        spot_change = spot.close - previous.states["SPOT"].close
        mark_change = perp.mark_price - previous.states["PERP"].mark_price
        repricing = spot_qty * spot_change + perp_size * mark_change
        payment = -perp_size * perp.mark_price * perp.funding_rate
        paid = fees[observation.timestamp] if observation.kind == "market" else 0.0
        residual = values[i] - values[i - 1] - (repricing + payment - paid)
        if abs(residual) > 1e-8:
            if observation.timestamp != liquidation_at:
                raise AssertionError(f"Unexplained NAV change at {observation.timestamp}: {residual}")
            liquidation_pnl += residual
        basis_pnl.append(repricing)
        funding_pnl.append(payment)
        size_seconds.append(spot_qty * (observation.timestamp - previous.timestamp).total_seconds())
    total_basis, total_funding, total_fees = math.fsum(basis_pnl), math.fsum(funding_pnl), math.fsum(fees.values())
    if not math.isclose(values[-1] - capital, total_basis + total_funding - total_fees + liquidation_pnl,
                        rel_tol=0, abs_tol=1e-7):
        raise AssertionError("Total PnL does not reconcile")
    return {
        "basis_pnl_usdt": total_basis, "funding_pnl_usdt": total_funding,
        "commissions_pnl_usdt": -total_fees, "liquidation_pnl_usdt": liquidation_pnl,
        "average_exposure_eth": math.fsum(size_seconds) / (observations[-1].timestamp - observations[0].timestamp).total_seconds(),
    }


def lending_curve(index_path, endpoints_path, start, end, capital):
    rows = read_csv(index_path)
    times = [timestamp(row["requested_utc"]) for row in rows]
    midnight = start.replace(hour=0, minute=0, second=0, microsecond=0)
    expected = [midnight + timedelta(days=i) for i in range(1, (end.date() - start.date()).days)]
    if times != [start, *expected, end]:
        raise ValueError("Aave indices must cover both boundaries and every intermediate UTC midnight")
    endpoints = json.loads(endpoints_path.read_text(encoding="utf-8"))
    for row, name in ((rows[0], "start"), (rows[-1], "end")):
        if any(value != str(endpoints[name][key]) for key, value in row.items()):
            raise ValueError(f"Daily index {name} differs from the verified endpoint")
    blocks = [int(row["block"]) for row in rows]
    indices = [int(row["index_raw"]) for row in rows]
    if any(b <= a for a, b in zip(blocks, blocks[1:])) or any(index < 10**27 for index in indices):
        raise ValueError("Daily indices must come from strictly increasing Ethereum blocks")
    if any(timestamp(row["block_utc"]) > time for row, time in zip(rows, times, strict=True)):
        raise ValueError("Daily index uses an Ethereum block after the valuation time")
    base = Decimal(str(capital)) / indices[0]
    return times, [float(base * index) for index in indices]


def plot_nav(times, curves, lend_times, lend_nav, figure_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (main, difference) = plt.subplots(2, 1, figsize=(9.0, 5.65), sharex=True,
                                           gridspec_kw={"height_ratios": [2.4, 1]}, layout="constrained")
    colors = {"FIXED": "#666a73", "BASE": "#365fa5", "NEW": "#b14b37", "LEND": "#187c74"}
    for name in ("FIXED", "BASE", "NEW"):
        main.plot(times, curves[name], label=name, color=colors[name], linewidth=1.3)
    main.plot(lend_times, lend_nav, label="LEND (дневные данные)", color=colors["LEND"], linewidth=1.7)
    main.set_title("Капитал стратегий на отложенной выборке", loc="left", weight="bold", fontsize=14, pad=10)
    main.set_ylabel("Капитал, USDT")
    main.legend(loc="upper left", ncol=4, frameon=False, handlelength=1.6, fontsize=9)
    main.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", " ")))
    delta = [new - base for new, base in zip(curves["NEW"], curves["BASE"], strict=True)]
    difference.axhline(0, color="#696d76", linewidth=0.8, linestyle="--")
    difference.plot(times, delta, color=colors["NEW"], linewidth=1.25)
    difference.scatter([times[-1]], [delta[-1]], color=colors["NEW"], s=18, zorder=3)
    difference.annotate(f"{delta[-1]:+.2f}".replace(".", ","), (times[-1], delta[-1]),
                        xytext=(6, 1), textcoords="offset points", va="center", color=colors["NEW"], weight="bold")
    difference.set_ylabel("NEW − BASE, USDT")
    difference.set_xlabel("2026 год, UTC")
    months = ["янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен"]
    ticks = [times[0].replace(month=i, day=1, hour=0) for i in range(1, 10)]
    difference.xaxis.set_major_locator(FixedLocator(mdates.date2num(ticks)))
    difference.set_xticklabels(months)
    difference.set_xlim(ticks[0] - timedelta(days=2), ticks[-1] + timedelta(days=12))
    for ax in (main, difference):
        ax.grid(axis="y", color="#e4e6eb", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(y=0.14)
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_dir / "holdout_nav.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/history"))
    parser.add_argument("--config", type=Path, default=Path("results/calibration/strategy_config.json"))
    parser.add_argument("--holdout-dir", type=Path, default=Path("results/holdout"))
    parser.add_argument("--aave-dir", type=Path, default=Path("data/aave"))
    parser.add_argument("--figure-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8"))["settings"]
    capital = settings["capital_usdt"]
    summary = {row["strategy"]: row for row in read_csv(args.holdout_dir / "holdout_summary.csv")}
    saved_nav = read_csv(args.holdout_dir / "holdout_nav.csv")
    sample = load_sample(args.data_dir, sample_period="holdout")
    times = [event.timestamp for event in sample.observations]
    if [timestamp(row["timestamp_utc"]) for row in saved_nav] != times:
        raise AssertionError("Current holdout timeline differs from the saved one")
    _, strategies = pair_strategies(sample, settings)
    curves, analysis = {}, {}
    for name, strategy in strategies.items():
        result = strategy.run(sample.observations)
        values = curves[name] = nav_series(result)
        if result.timestamps != times or values != [float(row[name]) for row in saved_nav]:
            raise AssertionError(f"{name} does not reproduce the saved holdout NAV")
        actions = Counter(action for _, _, action in strategy.executed_signals)
        analysis[name] = {
            **pair_attribution(sample.observations, result, values, capital, strategy.liquidation_at),
            "executed_increases": actions["increase"], "executed_reductions": actions["reduce"],
        }
    lend_times, lend_nav = lending_curve(args.aave_dir / "aave_v3_ethereum_usdt_daily_index.csv",
                                         args.aave_dir / "aave_v3_ethereum_usdt_index.json",
                                         times[0], times[-1], capital)
    if not math.isclose(lend_nav[-1], float(summary["LEND"]["final_nav_usdt"]), rel_tol=0, abs_tol=1e-8):
        raise AssertionError("Daily lending NAV differs from the holdout endpoint")
    summary["LEND"]["max_drawdown"] = max_drawdown(lend_nav)
    fieldnames = [*summary["FIXED"], *analysis["FIXED"], "nav_frequency"]
    with (args.holdout_dir / "holdout_analysis.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for name, row in summary.items():
            writer.writerow({**row, **analysis.get(name, {}), "nav_frequency": "daily" if name == "LEND" else "event"})
    forecast = strategies["NEW"]
    reasons = Counter(reason for _, reason, _ in forecast.increase_checks)
    report = {
        "pair_attribution": analysis,
        "new_upper_band_checks": dict(reasons),
        "new_accepted_signals": [{"signal_utc": time.isoformat(), "score_usdt": score}
                                 for time, reason, score in forecast.increase_checks if reason == "accepted"],
        "daily_lending_observations": len(lend_nav),
    }
    (args.holdout_dir / "holdout_diagnostics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    plot_nav(times, curves, lend_times, lend_nav, args.figure_dir)
    print(f"Reconciled {len(times)} pair valuations and {len(lend_nav)} lending index observations")


if __name__ == "__main__":
    main()

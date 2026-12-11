"""Synthetic liquidation paths for the fixed and dynamic pair strategies."""

import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from basis.accounting import Position
from basis.baseline_policy import Band
from basis.fractal_base import BandPair, BandParams
from basis.fractal_pair import FixedPair, HoldParams, MarketObservation
from fractal.core.entities import (
    SimplePerpEntity,
    SimplePerpGlobalState,
    SimpleSpotExchangeGlobalState,
)


START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def observation(hour, spot, mark, *, kind="market", rate=0.0):
    offset = timedelta(milliseconds=5) if kind == "funding" else timedelta()
    return MarketObservation(
        timestamp=START + timedelta(hours=hour) + offset,
        kind=kind,
        states={
            "SPOT": SimpleSpotExchangeGlobalState(close=spot),
            "PERP": SimplePerpGlobalState(mark_price=mark, funding_rate=rate),
        },
    )


def dynamic_pair():
    return BandPair(
        params=BandParams(
            quantity=1,
            opening_spot=100,
            margin=30,
            cash=10,
            maintenance_rate=0.02,
            band=Band(0.1, 0.2, 0.25),
            spot_fee=0.001,
            perp_fee=0.001,
            execution_lag_bars=1,
            trade_start_at=START + timedelta(hours=1),
        )
    )


class LiquidationTests(unittest.TestCase):
    def check_closed(self, strategy, events, liquidation_at, exit_at):
        result = strategy.run(events)
        self.assertEqual(strategy.liquidation_at, liquidation_at)
        self.assertEqual(strategy.spot_exit_at, exit_at)
        self.assertEqual(strategy.get_entity("SPOT").internal_state.amount, 0)
        self.assertEqual(strategy.get_entity("PERP").size, 0)
        self.assertEqual(result.balances[-1], result.balances[-2])
        return result

    def test_market_liquidation_sells_spot_next_hour(self):
        result = self.check_closed(
            dynamic_pair(),
            [observation(0, 100, 100), observation(1, 100, 130),
             observation(2, 125, 125), observation(3, 200, 200)],
            START + timedelta(hours=1),
            START + timedelta(hours=2),
        )
        self.assertAlmostEqual(sum(result.balances[-1].values()), 134.7748998999)

    def test_funding_liquidation_sells_spot_next_market_bar(self):
        self.check_closed(
            dynamic_pair(),
            [observation(0, 100, 100),
             observation(0, 100, 140, kind="funding", rate=0.0001),
             observation(1, 125, 125), observation(2, 200, 200)],
            START + timedelta(milliseconds=5),
            START + timedelta(hours=1),
        )

    def test_liquidation_cancels_pending_rebalance(self):
        strategy = dynamic_pair()
        self.check_closed(
            strategy,
            [observation(0, 100, 100), observation(1, 90, 90),
             observation(2, 130, 130), observation(3, 125, 125),
             observation(4, 200, 200)],
            START + timedelta(hours=2),
            START + timedelta(hours=3),
        )
        self.assertEqual(len(strategy.signal_history), 1)
        self.assertIsNone(strategy.pending)
        self.assertFalse(strategy.rebalances)

    def test_fixed_pair_uses_same_exit_rule(self):
        strategy = FixedPair(
            params=HoldParams(quantity=1, opening_spot=100, margin=30,
                              cash=10, maintenance_rate=0.02)
        )
        result = self.check_closed(
            strategy,
            [observation(0, 100, 100), observation(1, 100, 130),
             observation(2, 125, 125), observation(3, 200, 200)],
            START + timedelta(hours=1),
            START + timedelta(hours=2),
        )
        self.assertAlmostEqual(sum(result.balances[-1].values()), 135.0)

    def test_funding_can_prevent_liquidation_before_margin_check(self):
        independent = Position(quantity=1, spot_price=100, perp_mark=100,
                               margin=3, cash=0, maintenance_rate=0.02)
        independent.mark(perp=101)
        self.assertTrue(independent.breached)
        independent.settle_funding(rate=0.0003, settlement_mark=101)
        self.assertFalse(independent.breached)

        perp = SimplePerpEntity(trading_fee=0, max_leverage=50)
        perp.action_deposit(3)
        perp.update_state(SimplePerpGlobalState(mark_price=100))
        perp.action_open_position(-1)
        perp.update_state(SimplePerpGlobalState(mark_price=101, funding_rate=0.0003))
        self.assertEqual(perp.size, -1)
        self.assertAlmostEqual(perp.balance, independent.margin)


if __name__ == "__main__":
    unittest.main()

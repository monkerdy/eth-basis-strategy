"""Check that independent runs assign boundary settlements to the prior period."""

import sys
import unittest
from datetime import timedelta
from pathlib import Path

from basis.accounting import read_csv, timestamp
from basis.experiment_setup import CALIBRATION_END, HOLDOUT_END, period
from basis.fractal_pair import observations


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "history"


class PeriodBoundaryTests(unittest.TestCase):
    def test_split_counts_and_funding_after_last_close(self):
        rows = read_csv(DATA_DIR / "market.csv")
        self.assertEqual(
            [sum(period(timestamp(row["available_at_utc"])) == name for row in rows)
             for name in ("calibration", "holdout", "studied_pilot")],
            [19008, 5832, 2184],
        )
        calibration = observations(
            DATA_DIR,
            CALIBRATION_END + timedelta(hours=1, microseconds=-1),
            start=timestamp("2023-11-01T01:00:00Z"),
        )
        self.assertEqual(calibration[0].timestamp, timestamp("2023-11-01T01:00:00Z"))
        self.assertEqual(calibration[-1].kind, "funding")
        self.assertEqual(calibration[-1].timestamp,
                         timestamp("2026-01-01T00:00:00.008000Z"))

    def test_next_period_opens_after_boundary_funding(self):
        holdout = observations(
            DATA_DIR,
            HOLDOUT_END + timedelta(hours=1, microseconds=-1),
            start=timestamp("2026-01-01T01:00:00Z"),
        )
        self.assertEqual(holdout[0].kind, "market")
        self.assertEqual(holdout[0].timestamp, timestamp("2026-01-01T01:00:00Z"))
        self.assertEqual(holdout[-1].kind, "funding")
        self.assertEqual(holdout[-1].timestamp,
                         timestamp("2026-09-01T00:00:00.005000Z"))


if __name__ == "__main__":
    unittest.main()

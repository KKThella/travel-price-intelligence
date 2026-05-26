"""Tests for ZScoreDetector and IsolationForestDetector."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from intelligence.detector import IsolationForestDetector, ZScoreDetector

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_price_df(n=60, base_price=200.0, noise_std=10.0, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    prices = base_price + rng.normal(0, noise_std, n)
    return pd.DataFrame(
        {
            "date": dates,
            "price": prices,
            "day_of_week": dates.dayofweek,
            "month": dates.month,
        }
    )


# ---------------------------------------------------------------------------
# ZScoreDetector tests
# ---------------------------------------------------------------------------

class TestZScoreDetector:
    def test_zscore_adds_expected_columns(self):
        df = make_price_df(n=60, noise_std=10.0)
        out = ZScoreDetector().detect(df)
        for col in ("rolling_mean", "rolling_std", "zscore", "is_anomaly_zscore"):
            assert col in out.columns, f"Missing column: {col}"

    def test_zscore_flags_spike(self):
        df = make_price_df(n=60, noise_std=0.0)  # flat prices for clean spike
        df = df.copy()
        df.loc[45, "price"] = 900.0  # clear spike
        out = ZScoreDetector().detect(df, threshold=2.0)
        # The row at position 45 (after sort_values + reset_index) should be flagged
        assert out.loc[45, "is_anomaly_zscore"] is True or bool(out.loc[45, "is_anomaly_zscore"])

    def test_zscore_no_false_positives_on_flat(self):
        df = make_price_df(n=60, noise_std=0.0)  # perfectly flat
        out = ZScoreDetector().detect(df, threshold=2.0)
        assert out["is_anomaly_zscore"].sum() == 0

    def test_zscore_threshold_sensitivity(self):
        # Use a perfectly flat baseline so we can predict the spike's z-score precisely.
        # When price=600 is injected into a window of 200s, rolling_std is dominated by
        # the spike itself; empirically the z-score lands around 5.3.
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        prices = np.full(60, 200.0)
        df = pd.DataFrame({"date": dates, "price": prices,
                           "day_of_week": dates.dayofweek, "month": dates.month})
        df = df.copy()
        df.loc[50, "price"] = 600.0  # spike into flat 200 baseline

        out_low = ZScoreDetector().detect(df, threshold=2.0)
        # threshold=10.0 is well above the achievable z-score (~5.3) for this spike
        out_high = ZScoreDetector().detect(df, threshold=10.0)

        # With low threshold the spike at row 50 should be flagged
        assert bool(out_low.loc[50, "is_anomaly_zscore"]), "Spike should be flagged at threshold=2.0"
        # With very high threshold it should NOT be flagged
        assert not bool(out_high.loc[50, "is_anomaly_zscore"]), "Spike should NOT be flagged at threshold=10.0"


# ---------------------------------------------------------------------------
# IsolationForestDetector tests
# ---------------------------------------------------------------------------

class TestIsolationForestDetector:
    def _make_if_df(self, n=100, seed=7):
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        return pd.DataFrame(
            {
                "date": dates,
                "price": 300.0 + rng.normal(0, 20, n),
                "day_of_week": dates.dayofweek,
                "month": dates.month,
            }
        )

    def test_isolation_forest_returns_expected_columns(self):
        df = self._make_if_df()
        out = IsolationForestDetector().fit_predict(df)
        assert "is_anomaly_if" in out.columns
        assert "anomaly_score" in out.columns
        assert out["is_anomaly_if"].dtype == bool

    def test_isolation_forest_fit_predict_equivalence(self):
        df = self._make_if_df()

        det1 = IsolationForestDetector(random_state=42)
        out_fp = det1.fit_predict(df)

        det2 = IsolationForestDetector(random_state=42)
        out_chain = det2.fit(df).predict(df)

        pd.testing.assert_series_equal(
            out_fp["anomaly_score"].reset_index(drop=True),
            out_chain["anomaly_score"].reset_index(drop=True),
            check_names=False,
        )

    def test_isolation_forest_raises_without_fit(self):
        df = self._make_if_df()
        with pytest.raises(RuntimeError):
            IsolationForestDetector().predict(df)

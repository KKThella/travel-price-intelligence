"""Tests for KSDriftMonitor."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from intelligence.drift import KSDriftMonitor

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_drift_df(
    n_baseline: int = 180,
    n_current: int = 20,
    baseline_mean: float = 300.0,
    current_mean: float = 300.0,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_baseline + n_current
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    prices = np.concatenate(
        [
            rng.normal(baseline_mean, 20, n_baseline),
            rng.normal(current_mean, 20, n_current),
        ]
    )
    return pd.DataFrame({"date": dates, "price": prices})


EXPECTED_KEYS = {
    "ks_stat",
    "p_value",
    "is_drifting",
    "current_n",
    "baseline_n",
    "current_prices",
    "baseline_prices",
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestKSDriftMonitor:
    def test_no_drift_on_identical_distributions(self):
        """Same distribution → p-value should be high → is_drifting False."""
        df = make_drift_df(baseline_mean=300, current_mean=300)
        result = KSDriftMonitor().check(df, current_days=7, baseline_days=30)
        assert not result["is_drifting"]

    def test_drift_detected_on_shifted_distribution(self):
        """Current prices 2× higher than baseline → KS test should detect drift."""
        df = make_drift_df(
            n_baseline=180,
            n_current=20,
            baseline_mean=300,
            current_mean=600,
        )
        result = KSDriftMonitor().check(df, current_days=7, baseline_days=30)
        assert result["is_drifting"]

    def test_drift_result_has_all_keys(self):
        df = make_drift_df()
        result = KSDriftMonitor().check(df)
        assert EXPECTED_KEYS == set(result.keys())

    def test_drift_insufficient_data_returns_safe_defaults(self):
        """Only 3 rows → not enough for either window → safe defaults."""
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        df = pd.DataFrame({"date": dates, "price": [100.0, 200.0, 150.0]})
        result = KSDriftMonitor().check(df, current_days=7, baseline_days=30)
        assert not result["is_drifting"]
        assert result["p_value"] == pytest.approx(1.0)
        assert result["ks_stat"] == pytest.approx(0.0)

    def test_ks_stat_range(self):
        df = make_drift_df()
        result = KSDriftMonitor().check(df)
        assert 0.0 <= result["ks_stat"] <= 1.0
        assert 0.0 <= result["p_value"] <= 1.0

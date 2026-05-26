"""KS-test based price drift monitor."""
from __future__ import annotations

import pandas as pd
from scipy import stats


class KSDriftMonitor:
    def check(
        self,
        df: pd.DataFrame,
        date_col: str = "date",
        price_col: str = "price",
        current_days: int = 7,
        baseline_days: int = 30,
    ) -> dict:
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        max_date = df[date_col].max()

        current_start = max_date - pd.Timedelta(days=current_days - 1)
        baseline_end = current_start - pd.Timedelta(days=1)
        baseline_start = baseline_end - pd.Timedelta(days=baseline_days - 1)

        current_prices = df.loc[df[date_col] >= current_start, price_col].dropna().values
        baseline_prices = df.loc[
            (df[date_col] >= baseline_start) & (df[date_col] <= baseline_end),
            price_col,
        ].dropna().values

        if len(current_prices) < 2 or len(baseline_prices) < 2:
            return {
                "ks_stat": 0.0,
                "p_value": 1.0,
                "is_drifting": False,
                "current_n": len(current_prices),
                "baseline_n": len(baseline_prices),
                "current_prices": current_prices,
                "baseline_prices": baseline_prices,
            }

        ks_stat, p_value = stats.ks_2samp(current_prices, baseline_prices)
        return {
            "ks_stat": float(ks_stat),
            "p_value": float(p_value),
            "is_drifting": p_value < 0.05,
            "current_n": len(current_prices),
            "baseline_n": len(baseline_prices),
            "current_prices": current_prices,
            "baseline_prices": baseline_prices,
        }

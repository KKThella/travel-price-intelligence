"""Z-score and Isolation Forest anomaly detectors."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


class ZScoreDetector:
    def detect(
        self,
        df: pd.DataFrame,
        price_col: str = "price",
        window: int = 30,
        threshold: float = 2.0,
    ) -> pd.DataFrame:
        out = df.copy()
        out = out.sort_values("date").reset_index(drop=True)
        out["rolling_mean"] = out[price_col].rolling(window, min_periods=2).mean()
        out["rolling_std"] = out[price_col].rolling(window, min_periods=2).std()
        out["zscore"] = (out[price_col] - out["rolling_mean"]) / out["rolling_std"].replace(0, np.nan)
        out["is_anomaly_zscore"] = out["zscore"].abs() > threshold
        out["is_anomaly_zscore"] = out["is_anomaly_zscore"].fillna(False)
        return out


class IsolationForestDetector:
    def __init__(self, contamination: float = 0.05, random_state: int = 42):
        self.contamination = contamination
        self.random_state = random_state
        self._model: IsolationForest | None = None
        self._feature_cols: list[str] = []

    def fit(
        self,
        df: pd.DataFrame,
        feature_cols: list[str] | None = None,
    ) -> IsolationForestDetector:
        if feature_cols is None:
            feature_cols = ["price", "day_of_week", "month"]
        self._feature_cols = [c for c in feature_cols if c in df.columns]
        X = df[self._feature_cols].fillna(df[self._feature_cols].median())
        self._model = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
            n_estimators=100,
        )
        self._model.fit(X)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._model is None:
            raise RuntimeError("Call fit() before predict()")
        out = df.copy()
        X = out[self._feature_cols].fillna(out[self._feature_cols].median())
        out["anomaly_score"] = -self._model.score_samples(X)
        raw = self._model.predict(X)
        out["is_anomaly_if"] = raw == -1
        return out

    def fit_predict(self, df: pd.DataFrame, feature_cols: list[str] | None = None) -> pd.DataFrame:
        self.fit(df, feature_cols)
        return self.predict(df)

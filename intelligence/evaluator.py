"""Precision/recall evaluation framework for anomaly detectors."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


class ModelEvaluator:
    def evaluate(
        self,
        y_true: np.ndarray | list,
        y_scores: np.ndarray | list,
        threshold: float = 0.5,
    ) -> dict:
        y_true = np.asarray(y_true)
        y_scores = np.asarray(y_scores)
        y_pred = (y_scores >= threshold).astype(int)

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (cm[0, 0], 0, 0, cm[0, 0])

        precision = float(precision_score(y_true, y_pred, zero_division=0))
        recall = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        tnr = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "fpr": fpr,
            "tnr": tnr,
            "confusion_matrix": cm,
            "threshold": threshold,
            "n_positive": int(y_true.sum()),
            "n_negative": int((y_true == 0).sum()),
        }

    def threshold_curve(
        self,
        y_true: np.ndarray | list,
        y_scores: np.ndarray | list,
    ) -> pd.DataFrame:
        y_true = np.asarray(y_true)
        y_scores = np.asarray(y_scores)
        thresholds = np.linspace(y_scores.min(), y_scores.max(), 100)

        rows = []
        for t in thresholds:
            m = self.evaluate(y_true, y_scores, threshold=t)
            rows.append({
                "threshold": t,
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "fpr": m["fpr"],
            })
        return pd.DataFrame(rows)

    def load_labels(self, csv_path: str) -> pd.DataFrame:
        return pd.read_csv(csv_path, parse_dates=["date"])

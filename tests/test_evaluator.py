"""Tests for ModelEvaluator."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from intelligence.evaluator import ModelEvaluator

EXPECTED_EVAL_KEYS = {
    "precision",
    "recall",
    "f1",
    "fpr",
    "tnr",
    "confusion_matrix",
    "threshold",
    "n_positive",
    "n_negative",
}


class TestModelEvaluator:
    # ------------------------------------------------------------------
    # evaluate()
    # ------------------------------------------------------------------

    def test_evaluate_perfect_predictions(self):
        y_true   = [0, 0, 0, 1, 1, 1]
        y_scores = [0.1, 0.1, 0.1, 0.9, 0.9, 0.9]
        result = ModelEvaluator().evaluate(y_true, y_scores, threshold=0.5)
        assert result["precision"] == pytest.approx(1.0)
        assert result["recall"]    == pytest.approx(1.0)
        assert result["f1"]        == pytest.approx(1.0)
        assert result["fpr"]       == pytest.approx(0.0)

    def test_evaluate_all_wrong(self):
        """Classifier scores positives low and negatives high → worst case."""
        y_true   = [1, 1, 1, 0, 0, 0]
        y_scores = [0.1, 0.1, 0.1, 0.9, 0.9, 0.9]
        result = ModelEvaluator().evaluate(y_true, y_scores, threshold=0.5)
        assert result["recall"] == pytest.approx(0.0)
        # precision is 0 / 0 → zero_division=0 → 0.0
        assert result["precision"] == pytest.approx(0.0)
        assert result["fpr"] == pytest.approx(1.0)

    def test_evaluate_confusion_matrix_shape(self):
        y_true   = [0, 1, 0, 1]
        y_scores = [0.3, 0.8, 0.4, 0.7]
        result = ModelEvaluator().evaluate(y_true, y_scores, threshold=0.5)
        assert result["confusion_matrix"].shape == (2, 2)

    def test_evaluate_returns_all_keys(self):
        y_true   = [0, 0, 1, 1]
        y_scores = [0.2, 0.3, 0.7, 0.8]
        result = ModelEvaluator().evaluate(y_true, y_scores)
        assert EXPECTED_EVAL_KEYS == set(result.keys())

    # ------------------------------------------------------------------
    # threshold_curve()
    # ------------------------------------------------------------------

    def test_threshold_curve_shape(self):
        y_true   = [0] * 50 + [1] * 10
        y_scores = list(np.linspace(0, 1, 60))
        curve = ModelEvaluator().threshold_curve(y_true, y_scores)
        assert isinstance(curve, pd.DataFrame)
        assert curve.shape[0] == 100
        for col in ("threshold", "precision", "recall", "f1", "fpr"):
            assert col in curve.columns, f"Missing column: {col}"

    def test_threshold_curve_monotonicity(self):
        """Recall must be non-increasing as threshold rises."""
        y_true   = [0] * 50 + [1] * 10
        y_scores = list(np.linspace(0, 1, 60))
        curve = ModelEvaluator().threshold_curve(y_true, y_scores)
        curve = curve.sort_values("threshold").reset_index(drop=True)
        recall = curve["recall"].to_numpy()
        # Each step should be <= the previous (non-increasing)
        assert np.all(np.diff(recall) <= 1e-9), (
            "recall is not non-increasing as threshold rises"
        )

    # ------------------------------------------------------------------
    # load_labels()
    # ------------------------------------------------------------------

    def test_load_labels_returns_dataframe(self, tmp_path):
        csv_file = tmp_path / "labels.csv"
        csv_file.write_text(
            "date,route,true_label\n"
            "2024-01-01,JFK-LAX,0\n"
            "2024-01-02,JFK-LAX,1\n"
            "2024-01-03,JFK-LAX,0\n"
        )
        result = ModelEvaluator().load_labels(str(csv_file))
        assert isinstance(result, pd.DataFrame)
        assert "true_label" in result.columns

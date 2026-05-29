# tests/test_ids_integration.py
"""
Integration tests for the IDS evaluation pipeline.

These tests verify that:
1. Raw simulation logs can be windowed into (X, y) arrays.
2. The CNN–LSTM model can be instantiated and run predict/fit
   (even without PyTorch — it degrades to dummy mode).
3. The evaluation metrics computation is correct.

Run with:  python -m pytest tests/test_ids_integration.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from environment.sin_power_env import SINPowerEnv
from ids.evaluation import prepare_dataset, evaluate_model
from ids.cnn_lstm_model import CNNLSTMModel


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simulation_logger():
    """Run a 200-step scenario with an attack and return the logger."""
    scenario = {
        "duration": 200,
        "events": [
            {"time": 80, "action": "open_breaker", "source": "attacker", "target": "PLC1"},
            {"time": 150, "action": "dos_attack", "target": "HMI"},
        ],
        "power_system": {"base_load": 5.0, "num_buses": 3},
    }
    env = SINPowerEnv(scenario, seed=123)
    return env.run_scenario()


@pytest.fixture
def windowed_data(simulation_logger):
    """Prepare windowed dataset from simulation logs."""
    return prepare_dataset(simulation_logger, window_size=20)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestDatasetPreparation:
    """Verify prepare_dataset output shape and labels."""

    def test_output_shapes(self, windowed_data):
        X, y = windowed_data
        assert X.ndim == 3, "X should be 3-D (n_windows, window_size, n_features)"
        assert y.ndim == 1, "y should be 1-D"
        assert X.shape[0] == y.shape[0]
        assert X.shape[1] == 20  # window_size

    def test_has_attack_labels(self, windowed_data):
        _, y = windowed_data
        assert 1 in y, "At least some windows should be labelled as attack."

    def test_has_normal_labels(self, windowed_data):
        _, y = windowed_data
        assert 0 in y, "At least some windows should be labelled as normal."

    def test_empty_logger(self):
        """prepare_dataset should handle an empty logger gracefully."""
        from environment.logger import DataLogger
        logger = DataLogger()
        X, y = prepare_dataset(logger, window_size=10)
        assert X.shape[0] == 0
        assert y.shape[0] == 0


class TestCNNLSTMModel:
    """Test the CNN–LSTM model wrapper (may run in dummy mode)."""

    def test_predict_shape(self, windowed_data):
        X, y = windowed_data
        if X.shape[0] == 0:
            pytest.skip("No data to test.")
        model = CNNLSTMModel(
            n_features=X.shape[2],
            window_size=X.shape[1],
            epochs=1,
        )
        preds = model.predict(X[:5])
        assert preds.shape == (5,)

    def test_predict_proba_shape(self, windowed_data):
        X, _ = windowed_data
        if X.shape[0] == 0:
            pytest.skip("No data to test.")
        model = CNNLSTMModel(
            n_features=X.shape[2],
            window_size=X.shape[1],
            epochs=1,
        )
        probs = model.predict_proba(X[:5])
        assert probs.shape == (5, 2)  # binary classification

    def test_fit_returns_history(self, windowed_data):
        X, y = windowed_data
        if X.shape[0] == 0:
            pytest.skip("No data to test.")
        model = CNNLSTMModel(
            n_features=X.shape[2],
            window_size=X.shape[1],
            epochs=2,
        )
        history = model.fit(X, y)
        assert isinstance(history, list)
        assert len(history) >= 1


class TestEvaluateModel:
    """Test metric computation."""

    def test_perfect_predictions(self):
        y_true = np.array([0, 0, 1, 1, 1])
        # Simulate a model that returns perfect predictions
        class _PerfectModel:
            def predict(self, X):
                return y_true
        metrics = evaluate_model(_PerfectModel(), np.zeros((5, 1)), y_true)
        assert metrics["accuracy"] == 1.0
        assert metrics["f1"] == 1.0

    def test_metric_keys(self, windowed_data):
        X, y = windowed_data
        if X.shape[0] == 0:
            pytest.skip("No data.")
        model = CNNLSTMModel(
            n_features=X.shape[2],
            window_size=X.shape[1],
            epochs=1,
        )
        model.fit(X, y)
        metrics = evaluate_model(model, X, y)
        for key in ("accuracy", "precision", "recall", "f1", "confusion_matrix"):
            assert key in metrics

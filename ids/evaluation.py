# ids/evaluation.py
"""
Functions to evaluate IDS performance on synthetic SCADA data.

This module ties together the :mod:`environment` (data generation) and
:mod:`ids` (model + explainability) packages.  The main entry points are:

* :func:`run_experiments` — generate data from one or more scenarios,
  train the CNN–LSTM, and collect metrics.
* :func:`evaluate_model` — compute classification metrics on a
  pre-generated test set.
* :func:`prepare_dataset` — convert raw ``DataLogger`` output into
  windowed ``(X, y)`` arrays suitable for the CNN–LSTM.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def prepare_dataset(
    logger: Any,
    *,
    window_size: int = 50,
    label_key: str = "action",
    normal_label: str = "no_attack",
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert raw DataLogger streams into windowed ``(X, y)`` arrays.

    Parameters
    ----------
    logger : DataLogger
        A populated logger from a completed simulation run.
    window_size : int
        Number of consecutive time steps per sample window.
    label_key : str
        Event-log key used to determine attack / normal label.
    normal_label : str
        Value of *label_key* that denotes normal (non-attack) activity.

    Returns
    -------
    X : ndarray, shape (n_windows, window_size, n_features)
    y : ndarray, shape (n_windows,)
        0 = normal, 1 = attack.
    """
    # Build per-time-step feature vectors from physical logs
    phys = logger.physical_logs
    if not phys:
        return np.empty((0, window_size, 0)), np.empty(0, dtype=int)

    # Determine numeric feature columns (exclude metadata)
    skip_keys = {"is_synthetic", "sim_time", "time_step", "log_type"}
    feature_keys: List[str] = []
    for key in sorted(phys[0].keys()):
        if key not in skip_keys and isinstance(phys[0][key], (int, float)):
            feature_keys.append(key)

    n_features = len(feature_keys)
    n_steps = len(phys)

    # Flatten into a 2-D array (n_steps, n_features)
    data = np.zeros((n_steps, n_features), dtype=np.float32)
    for t, record in enumerate(phys):
        for j, key in enumerate(feature_keys):
            data[t, j] = float(record.get(key, 0.0))

    # Build per-step labels from event logs
    # Map event times to set of action strings
    event_times: Dict[int, List[str]] = {}
    for evt in logger.event_logs:
        t = evt.get("time", evt.get("time_logged"))
        if t is not None:
            event_times.setdefault(int(t), []).append(
                evt.get(label_key, normal_label)
            )

    step_labels = np.zeros(n_steps, dtype=int)
    for t in range(n_steps):
        sim_time = phys[t].get("sim_time", t)
        actions = event_times.get(int(sim_time), [])
        if any(a != normal_label for a in actions):
            step_labels[t] = 1

    # Create sliding windows
    n_windows = n_steps - window_size + 1
    if n_windows <= 0:
        return np.empty((0, window_size, n_features)), np.empty(0, dtype=int)

    X = np.zeros((n_windows, window_size, n_features), dtype=np.float32)
    y = np.zeros(n_windows, dtype=int)
    for i in range(n_windows):
        X[i] = data[i : i + window_size]
        # Label the window as attack if any step in the window is attack
        y[i] = 1 if step_labels[i : i + window_size].any() else 0

    return X, y


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    """Compute classification metrics for a trained IDS model.

    Parameters
    ----------
    model : CNNLSTMModel
        Trained model with a ``predict(X)`` method.
    X_test, y_test : ndarray
        Test data and labels.

    Returns
    -------
    dict
        Keys: ``accuracy``, ``precision``, ``recall``, ``f1``,
        ``confusion_matrix``, ``n_samples``.
    """
    y_pred = model.predict(X_test)
    n = len(y_test)
    correct = int((y_pred == y_test).sum())
    accuracy = correct / max(n, 1)

    # Binary metrics (class 1 = attack)
    tp = int(((y_pred == 1) & (y_test == 1)).sum())
    fp = int(((y_pred == 1) & (y_test == 0)).sum())
    fn = int(((y_pred == 0) & (y_test == 1)).sum())
    tn = int(((y_pred == 0) & (y_test == 0)).sum())

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall) / max(precision + recall, 1e-9)

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "n_samples": n,
    }


def run_experiments(
    scenario_configs: List[Dict[str, Any]],
    *,
    window_size: int = 50,
    train_ratio: float = 0.7,
    model_kwargs: Optional[Dict[str, Any]] = None,
    verbose: bool = False,
    output_dir: str = "output",
) -> Dict[str, Any]:
    """End-to-end experiment runner.

    1. Generate synthetic data from each scenario.
    2. Merge, window, and split into train/test.
    3. Train the CNN–LSTM IDS.
    4. Evaluate and return metrics.

    Parameters
    ----------
    scenario_configs : list[dict]
        One or more scenario configuration dicts.
    window_size : int
        Sliding window length.
    train_ratio : float
        Fraction of data used for training.
    model_kwargs : dict, optional
        Extra keyword arguments forwarded to :class:`CNNLSTMModel`.
    verbose : bool
        Print progress.
    output_dir : str
        Directory to write exported logs.

    Returns
    -------
    dict
        Keys: ``metrics``, ``history``, ``model``, ``logger_summaries``.
    """
    from environment.sin_power_env import SINPowerEnv
    from .cnn_lstm_model import CNNLSTMModel

    model_kwargs = model_kwargs or {}
    all_X: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    logger_summaries: List[Dict[str, int]] = []

    for idx, cfg in enumerate(scenario_configs):
        if verbose:
            print(f"[Experiment] Running scenario {idx + 1}/{len(scenario_configs)}…")
        env = SINPowerEnv(cfg)
        data_logger = env.run_scenario(verbose=verbose)
        data_logger.export(output_dir=os.path.join(output_dir, f"scenario_{idx}"))
        logger_summaries.append(data_logger.summary())

        X, y = prepare_dataset(data_logger, window_size=window_size)
        if X.shape[0] > 0:
            all_X.append(X)
            all_y.append(y)

    if not all_X:
        return {
            "metrics": {},
            "history": [],
            "model": None,
            "logger_summaries": logger_summaries,
        }

    X_all = np.concatenate(all_X)
    y_all = np.concatenate(all_y)

    # Shuffle and split
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X_all))
    X_all, y_all = X_all[perm], y_all[perm]

    split = int(len(X_all) * train_ratio)
    X_train, y_train = X_all[:split], y_all[:split]
    X_test, y_test = X_all[split:], y_all[split:]

    n_features = X_train.shape[2]
    model = CNNLSTMModel(
        n_features=n_features,
        window_size=window_size,
        **model_kwargs,
    )

    if verbose:
        print(f"[Experiment] Training on {len(X_train)} windows…")
    history = model.fit(X_train, y_train, verbose=verbose)

    metrics = evaluate_model(model, X_test, y_test)
    if verbose:
        print(f"[Experiment] Test metrics: {metrics}")

    return {
        "metrics": metrics,
        "history": history,
        "model": model,
        "logger_summaries": logger_summaries,
    }

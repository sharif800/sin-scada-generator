# ids/shap_explainer.py
"""
SHAP explanation utilities to interpret IDS outputs.

This module provides a thin wrapper around the ``shap`` library that makes
it easy to compute and visualise feature-importance explanations for
individual IDS predictions.  The explanations can be presented to human
operators as part of the human-factors evaluation (one of the dissertation's
dual aims).

Supported explainer back-ends
-----------------------------
* **KernelExplainer** — model-agnostic; works with any ``predict_proba``
  callable, including the CNN–LSTM wrapper.
* **DeepExplainer** — (planned) uses PyTorch hooks for faster computation
  on neural nets.

Usage
-----
>>> from ids.shap_explainer import SHAPExplainer
>>> explainer = SHAPExplainer(model, background_data)
>>> shap_values = explainer.explain(sample)
>>> explainer.plot(shap_values)
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np

# ---------------------------------------------------------------------------
# Attempt SHAP import; degrade gracefully
# ---------------------------------------------------------------------------
try:
    import shap

    _SHAP_AVAILABLE = True
except ImportError:
    _SHAP_AVAILABLE = False


class SHAPExplainer:
    """Wrapper for SHAP-based explanations of IDS predictions.

    Parameters
    ----------
    model : object
        A trained IDS model exposing ``predict_proba(X)`` or any callable
        that maps an input array to class probabilities.
    background_data : ndarray
        Representative background dataset used by KernelExplainer to
        estimate Shapley values.  Typically a small sample of normal
        traffic windows.
    feature_names : list[str], optional
        Human-readable names for each input feature.
    method : {"kernel", "deep"}
        Explainer algorithm.  ``"deep"`` requires SHAP ≥ 0.41 and a
        PyTorch model; falls back to ``"kernel"`` otherwise.
    """

    def __init__(
        self,
        model: Any,
        background_data: np.ndarray,
        *,
        feature_names: Optional[List[str]] = None,
        method: str = "kernel",
    ) -> None:
        self.model = model
        self.background_data = background_data
        self.feature_names = feature_names
        self.method = method
        self._explainer: Optional[Any] = None

        if _SHAP_AVAILABLE:
            predict_fn = self._get_predict_fn()
            if method == "kernel":
                self._explainer = shap.KernelExplainer(predict_fn, background_data)
            # "deep" support can be added here when integrating PyTorch hooks
        else:
            import warnings
            warnings.warn(
                "shap library is not installed. SHAPExplainer will return "
                "dummy zero-valued explanations. Install shap with: "
                "pip install shap",
                stacklevel=2,
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def explain(
        self,
        X: np.ndarray,
        *,
        nsamples: int = 100,
    ) -> np.ndarray:
        """Compute SHAP values for input samples *X*.

        Parameters
        ----------
        X : ndarray
            Input data — shape must match what the model expects.
        nsamples : int
            Number of samples for kernel SHAP estimation.

        Returns
        -------
        ndarray
            SHAP values with the same shape as *X* (per-class if
            multi-class).
        """
        if self._explainer is not None:
            return self._explainer.shap_values(X, nsamples=nsamples)

        # Dummy fallback: zeros
        return np.zeros_like(X)

    def explain_single(
        self,
        x: np.ndarray,
        *,
        nsamples: int = 100,
        class_idx: int = 1,
    ) -> Dict[str, Any]:
        """Explain a single sample and return a structured report.

        Parameters
        ----------
        x : ndarray
            A single input sample (1-D or with a leading batch dim of 1).
        class_idx : int
            Which output class to explain (default 1 = "attack").

        Returns
        -------
        dict
            Keys: ``shap_values``, ``base_value``, ``prediction``,
            ``feature_names``, ``top_features``.
        """
        if x.ndim == 1:
            x = x.reshape(1, -1)
        elif x.ndim > 2:
            # Flatten window for kernel explainer
            original_shape = x.shape
            x = x.reshape(1, -1)

        sv = self.explain(x, nsamples=nsamples)
        if isinstance(sv, list):
            sv = sv[class_idx]  # multi-output

        sv_flat = sv.flatten()
        n_feats = len(sv_flat)
        names = self.feature_names or [f"feat_{i}" for i in range(n_feats)]
        names = names[:n_feats]

        # Top contributing features (by absolute SHAP value)
        top_idx = np.argsort(np.abs(sv_flat))[::-1][:5]
        top_features = [
            {"feature": names[i], "shap_value": float(sv_flat[i])}
            for i in top_idx
        ]

        predict_fn = self._get_predict_fn()
        pred = predict_fn(x)

        return {
            "shap_values": sv_flat.tolist(),
            "prediction": pred.tolist() if hasattr(pred, "tolist") else pred,
            "feature_names": names,
            "top_features": top_features,
        }

    def plot(
        self,
        shap_values: Any,
        X: Optional[np.ndarray] = None,
        *,
        plot_type: str = "summary",
    ) -> None:
        """Render a SHAP visualisation (requires matplotlib).

        Parameters
        ----------
        shap_values : ndarray or shap.Explanation
        X : ndarray, optional
            Feature matrix for summary / dependence plots.
        plot_type : {"summary", "bar", "waterfall", "force"}
        """
        if not _SHAP_AVAILABLE:
            print("[SHAPExplainer] shap not installed — skipping plot.")
            return

        if plot_type == "summary":
            shap.summary_plot(shap_values, X, feature_names=self.feature_names)
        elif plot_type == "bar":
            shap.summary_plot(
                shap_values, X, feature_names=self.feature_names, plot_type="bar"
            )
        elif plot_type == "waterfall":
            if hasattr(shap, "plots"):
                shap.plots.waterfall(shap_values[0])
            else:
                print("[SHAPExplainer] waterfall plot requires shap >= 0.40")
        elif plot_type == "force":
            shap.force_plot(
                self._explainer.expected_value if self._explainer else 0,
                shap_values,
                X,
                feature_names=self.feature_names,
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_predict_fn(self) -> Callable:
        """Return a callable that maps input arrays to probabilities."""
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba
        if callable(self.model):
            return self.model
        raise TypeError(
            "Model must expose predict_proba() or be callable."
        )

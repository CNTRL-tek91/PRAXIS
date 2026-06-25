"""
PRAXIS — SHAP Explainability
===============================
Model-agnostic explainability using SHAP for the outcome prediction
model. Generates feature importance plots and individual explanations.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """SHAP-based model explanations for clinical predictions."""

    def __init__(self):
        self.explainer = None
        self.feature_names: list[str] = []
        self.shap_values = None
        self.base_value = None

    def fit(
        self,
        model_fn,
        X_background: np.ndarray,
        feature_names: Optional[list[str]] = None,
        method: str = "kernel",
    ):
        """
        Initialize the SHAP explainer.

        Args:
            model_fn:      callable(X) -> predictions
            X_background:  (N, D) background dataset for SHAP
            feature_names: list of feature names
            method:        'kernel', 'tree', or 'gradient'
        """
        self.feature_names = feature_names or [f"f_{i}" for i in range(X_background.shape[1])]

        try:
            import shap

            if method == "kernel":
                # Subsample background for speed
                n_bg = min(100, len(X_background))
                bg = X_background[np.random.choice(len(X_background), n_bg, replace=False)]
                self.explainer = shap.KernelExplainer(model_fn, bg)
            elif method == "tree":
                self.explainer = shap.TreeExplainer(model_fn)
            elif method == "gradient":
                self.explainer = shap.GradientExplainer(model_fn, X_background)
            else:
                raise ValueError(f"Unknown method: {method}")

            logger.info("SHAP explainer initialized (method=%s)", method)

        except ImportError:
            logger.warning("shap not installed — using permutation importance fallback")
            self._setup_permutation_fallback(model_fn, X_background)

    def _setup_permutation_fallback(self, model_fn, X_background: np.ndarray):
        """Permutation-based feature importance when SHAP is unavailable."""
        self._model_fn = model_fn
        self._X_bg = X_background
        self.base_value = float(np.mean(model_fn(X_background)))

    def explain(self, X: np.ndarray, max_samples: int = 50) -> dict:
        """
        Compute SHAP values for the given samples.

        Returns:
            dict with shap_values, base_value, feature_importance
        """
        X = X[:max_samples]

        if self.explainer is not None:
            import shap
            shap_vals = self.explainer.shap_values(X)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]  # Binary: use positive class
            self.shap_values = shap_vals
            self.base_value = float(self.explainer.expected_value
                                     if np.isscalar(self.explainer.expected_value)
                                     else self.explainer.expected_value[1])
        else:
            # Permutation importance fallback
            shap_vals = self._permutation_importance(X)
            self.shap_values = shap_vals

        # Feature importance (mean |SHAP|)
        importance = pd.DataFrame({
            "feature": self.feature_names,
            "mean_abs_shap": np.mean(np.abs(shap_vals), axis=0),
            "mean_shap": np.mean(shap_vals, axis=0),
        }).sort_values("mean_abs_shap", ascending=False)

        return {
            "shap_values": shap_vals,
            "base_value": self.base_value,
            "feature_importance": importance,
            "n_samples": len(X),
        }

    def explain_single(self, x: np.ndarray) -> dict:
        """Explain a single prediction."""
        if x.ndim == 1:
            x = x.reshape(1, -1)

        result = self.explain(x, max_samples=1)
        shap_vals = result["shap_values"][0]

        # Top contributing features
        contributions = []
        for i, (name, val) in enumerate(zip(self.feature_names, shap_vals)):
            contributions.append({
                "feature": name,
                "shap_value": round(float(val), 4),
                "feature_value": round(float(x[0, i]), 4),
                "direction": "increases risk" if val > 0 else "decreases risk",
            })

        contributions.sort(key=lambda c: abs(c["shap_value"]), reverse=True)

        return {
            "base_value": self.base_value,
            "prediction": float(self.base_value + sum(shap_vals)),
            "top_contributions": contributions[:10],
        }

    def _permutation_importance(self, X: np.ndarray, n_repeats: int = 5) -> np.ndarray:
        """Compute permutation-based pseudo-SHAP values."""
        baseline_preds = self._model_fn(X)
        n_features = X.shape[1]
        importance = np.zeros_like(X)

        for j in range(n_features):
            delta_sum = np.zeros(len(X))
            for _ in range(n_repeats):
                X_perm = X.copy()
                X_perm[:, j] = np.random.permutation(X_perm[:, j])
                perm_preds = self._model_fn(X_perm)
                delta_sum += baseline_preds - perm_preds
            importance[:, j] = delta_sum / n_repeats

        return importance

    def generate_report(self, X: np.ndarray) -> str:
        """Generate a human-readable explainability report."""
        result = self.explain(X)
        importance = result["feature_importance"]

        lines = [
            "# PRAXIS Model Explainability Report",
            f"\nAnalyzed {result['n_samples']} samples",
            f"Base prediction: {result['base_value']:.4f}",
            "\n## Top 15 Most Important Features\n",
        ]

        for _, row in importance.head(15).iterrows():
            direction = "+" if row["mean_shap"] > 0 else "-"
            lines.append(
                f"  {direction} {row['feature']}: "
                f"|SHAP| = {row['mean_abs_shap']:.4f}"
            )

        return "\n".join(lines)

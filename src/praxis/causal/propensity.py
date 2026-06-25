"""
PRAXIS — Propensity Score Modeling
====================================
Estimates propensity scores for treatment assignment (vasopressor
administration) using logistic regression and gradient boosting.
Includes overlap diagnostics and propensity score matching.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_predict
from scipy import stats

logger = logging.getLogger(__name__)


class PropensityScoreModel:
    """Estimate propensity scores and perform matching/diagnostics."""

    def __init__(
        self,
        method: str = "logistic",
        random_state: int = 42,
    ):
        self.method = method
        self.random_state = random_state
        self.model = None
        self.feature_names: list[str] = []
        self.propensity_scores: Optional[np.ndarray] = None

        if method == "logistic":
            self.model = LogisticRegression(
                max_iter=1000, random_state=random_state, class_weight="balanced"
            )
        elif method == "gbm":
            self.model = GradientBoostingClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                random_state=random_state,
            )
        else:
            raise ValueError(f"Unknown method: {method}. Use 'logistic' or 'gbm'.")

    # ── Fitting ─────────────────────────────────────────────────

    def fit(self, X: pd.DataFrame, treatment: pd.Series) -> "PropensityScoreModel":
        """Fit the propensity score model."""
        self.feature_names = list(X.columns)
        self.model.fit(X, treatment)

        # Cross-validated propensity scores (avoids overfitting)
        self.propensity_scores = cross_val_predict(
            self.model, X, treatment, cv=5, method="predict_proba"
        )[:, 1]

        logger.info(
            "Propensity scores: mean=%.3f, std=%.3f, range=[%.3f, %.3f]",
            self.propensity_scores.mean(), self.propensity_scores.std(),
            self.propensity_scores.min(), self.propensity_scores.max(),
        )
        return self

    def predict_propensity(self, X: pd.DataFrame) -> np.ndarray:
        """Predict propensity scores for new data."""
        return self.model.predict_proba(X)[:, 1]

    # ── Matching ────────────────────────────────────────────────

    def match(
        self,
        treatment: pd.Series,
        caliper: float = 0.1,
        ratio: int = 1,
    ) -> pd.DataFrame:
        """
        1:N nearest-neighbor propensity score matching with caliper.

        Returns DataFrame with columns: treated_idx, control_idx, ps_diff
        """
        if self.propensity_scores is None:
            raise RuntimeError("Call fit() before match()")

        ps = self.propensity_scores
        treated_idx = np.where(treatment == 1)[0]
        control_idx = np.where(treatment == 0)[0]

        matches = []
        used_controls = set()

        for t_idx in treated_idx:
            ps_t = ps[t_idx]
            # Find nearest controls within caliper
            diffs = np.abs(ps[control_idx] - ps_t)
            candidates = np.argsort(diffs)

            matched = 0
            for c_pos in candidates:
                c_idx = control_idx[c_pos]
                if c_idx in used_controls:
                    continue
                if diffs[c_pos] > caliper:
                    break
                matches.append({
                    "treated_idx": t_idx,
                    "control_idx": c_idx,
                    "ps_treated": ps_t,
                    "ps_control": ps[c_idx],
                    "ps_diff": diffs[c_pos],
                })
                used_controls.add(c_idx)
                matched += 1
                if matched >= ratio:
                    break

        match_df = pd.DataFrame(matches)
        logger.info(
            "Matched %d treated to %d controls (%.1f%% matched)",
            len(treated_idx), len(match_df),
            100 * len(match_df) / max(len(treated_idx), 1),
        )
        return match_df

    # ── Balance Diagnostics ─────────────────────────────────────

    def compute_smd(
        self,
        X: pd.DataFrame,
        treatment: pd.Series,
        matched_indices: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Compute Standardized Mean Differences (SMD) before and after matching.
        SMD < 0.1 indicates good balance.
        """
        results = []

        for col in X.columns:
            treated_vals = X.loc[treatment == 1, col]
            control_vals = X.loc[treatment == 0, col]

            # Pre-matching SMD
            smd_before = self._smd(treated_vals.values, control_vals.values)

            # Post-matching SMD
            smd_after = np.nan
            if matched_indices is not None and not matched_indices.empty:
                t_idx = matched_indices["treated_idx"].values
                c_idx = matched_indices["control_idx"].values
                matched_t = X.iloc[t_idx][col].values
                matched_c = X.iloc[c_idx][col].values
                smd_after = self._smd(matched_t, matched_c)

            results.append({
                "feature": col,
                "smd_before": round(smd_before, 4),
                "smd_after": round(smd_after, 4) if not np.isnan(smd_after) else np.nan,
                "balanced_before": abs(smd_before) < 0.1,
                "balanced_after": abs(smd_after) < 0.1 if not np.isnan(smd_after) else None,
            })

        smd_df = pd.DataFrame(results)
        logger.info(
            "Balance: %d/%d features balanced before, %d/%d after matching",
            smd_df["balanced_before"].sum(), len(smd_df),
            smd_df["balanced_after"].sum() if smd_df["balanced_after"].notna().any() else 0,
            len(smd_df),
        )
        return smd_df

    @staticmethod
    def _smd(treated: np.ndarray, control: np.ndarray) -> float:
        """Standardized mean difference."""
        mean_diff = np.mean(treated) - np.mean(control)
        pooled_std = np.sqrt((np.var(treated) + np.var(control)) / 2)
        if pooled_std == 0:
            return 0.0
        return mean_diff / pooled_std

    def overlap_diagnostics(self, treatment: pd.Series) -> dict:
        """Check propensity score overlap between treated and control."""
        if self.propensity_scores is None:
            raise RuntimeError("Call fit() before overlap_diagnostics()")

        ps = self.propensity_scores
        ps_treated = ps[treatment == 1]
        ps_control = ps[treatment == 0]

        # KS test for distribution difference
        ks_stat, ks_p = stats.ks_2samp(ps_treated, ps_control)

        # Overlap region
        overlap_min = max(ps_treated.min(), ps_control.min())
        overlap_max = min(ps_treated.max(), ps_control.max())
        n_in_overlap = ((ps >= overlap_min) & (ps <= overlap_max)).sum()

        diagnostics = {
            "treated_mean_ps": float(ps_treated.mean()),
            "control_mean_ps": float(ps_control.mean()),
            "treated_std_ps": float(ps_treated.std()),
            "control_std_ps": float(ps_control.std()),
            "ks_statistic": float(ks_stat),
            "ks_pvalue": float(ks_p),
            "overlap_range": (float(overlap_min), float(overlap_max)),
            "pct_in_overlap": float(n_in_overlap / len(ps) * 100),
        }

        logger.info("Overlap: %.1f%% of samples in common support", diagnostics["pct_in_overlap"])
        return diagnostics

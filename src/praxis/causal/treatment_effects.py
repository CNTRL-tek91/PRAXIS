"""
PRAXIS — Treatment Effect Estimation
=======================================
Estimates causal treatment effects using IPW, doubly-robust AIPW,
and heterogeneous effects via Causal Forest (EconML).

Treatment: Vasopressor administration
Outcome:   ICU mortality
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

logger = logging.getLogger(__name__)


class TreatmentEffectEstimator:
    """Estimate ATE, ATT, and CATE for clinical interventions."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.results: dict = {}

    # ── ATE via Inverse Probability Weighting ───────────────────

    def ate_ipw(
        self,
        outcome: np.ndarray,
        treatment: np.ndarray,
        propensity: np.ndarray,
        trim: float = 0.05,
    ) -> dict:
        """
        Average Treatment Effect via IPW (Horvitz-Thompson estimator).

        Args:
            outcome:    (N,) binary or continuous outcome
            treatment:  (N,) binary treatment indicator
            propensity: (N,) estimated P(T=1|X)
            trim:       clip propensity scores to [trim, 1-trim]
        """
        ps = np.clip(propensity, trim, 1 - trim)

        # IPW weights
        w1 = treatment / ps
        w0 = (1 - treatment) / (1 - ps)

        # Weighted outcomes
        y1 = np.sum(w1 * outcome) / np.sum(w1)
        y0 = np.sum(w0 * outcome) / np.sum(w0)
        ate = y1 - y0

        # Bootstrap CI
        ci_low, ci_high = self._bootstrap_ci(
            outcome, treatment, propensity, method="ipw", trim=trim
        )

        result = {
            "method": "IPW",
            "ate": float(ate),
            "y1_mean": float(y1),
            "y0_mean": float(y0),
            "ci_95_low": float(ci_low),
            "ci_95_high": float(ci_high),
            "n_treated": int(treatment.sum()),
            "n_control": int((1 - treatment).sum()),
        }
        self.results["ipw"] = result
        logger.info("IPW ATE: %.4f [%.4f, %.4f]", ate, ci_low, ci_high)
        return result

    # ── ATE via Doubly Robust (AIPW) ────────────────────────────

    def ate_aipw(
        self,
        X: pd.DataFrame,
        outcome: np.ndarray,
        treatment: np.ndarray,
        propensity: np.ndarray,
        trim: float = 0.05,
    ) -> dict:
        """
        Doubly-robust ATE via Augmented IPW.
        Consistent if EITHER the propensity model OR the outcome model is correct.
        """
        ps = np.clip(propensity, trim, 1 - trim)

        # Fit outcome models
        mu1_model = GradientBoostingRegressor(
            n_estimators=100, max_depth=3, random_state=self.random_state
        )
        mu0_model = GradientBoostingRegressor(
            n_estimators=100, max_depth=3, random_state=self.random_state
        )

        treated_mask = treatment == 1
        if treated_mask.sum() > 0:
            mu1_model.fit(X[treated_mask], outcome[treated_mask])
        if (~treated_mask).sum() > 0:
            mu0_model.fit(X[~treated_mask], outcome[~treated_mask])

        mu1_hat = mu1_model.predict(X)
        mu0_hat = mu0_model.predict(X)

        # AIPW scores
        score1 = mu1_hat + treatment * (outcome - mu1_hat) / ps
        score0 = mu0_hat + (1 - treatment) * (outcome - mu0_hat) / (1 - ps)
        tau = score1 - score0

        ate = float(np.mean(tau))
        se = float(np.std(tau) / np.sqrt(len(tau)))
        ci_low = ate - 1.96 * se
        ci_high = ate + 1.96 * se

        result = {
            "method": "AIPW (Doubly Robust)",
            "ate": ate,
            "se": se,
            "ci_95_low": ci_low,
            "ci_95_high": ci_high,
            "n": len(outcome),
        }
        self.results["aipw"] = result
        logger.info("AIPW ATE: %.4f [%.4f, %.4f]", ate, ci_low, ci_high)
        return result

    # ── ATT (Average Treatment Effect on the Treated) ───────────

    def att_ipw(
        self,
        outcome: np.ndarray,
        treatment: np.ndarray,
        propensity: np.ndarray,
        trim: float = 0.05,
    ) -> dict:
        """ATT via IPW — effect specifically among those who received treatment."""
        ps = np.clip(propensity, trim, 1 - trim)

        treated = treatment == 1
        y1_mean = outcome[treated].mean()

        # Reweight controls to look like treated
        w = ps[~treated] / (1 - ps[~treated])
        y0_mean = np.average(outcome[~treated], weights=w)

        att = float(y1_mean - y0_mean)

        result = {
            "method": "ATT (IPW)",
            "att": att,
            "y1_mean": float(y1_mean),
            "y0_counterfactual": float(y0_mean),
            "n_treated": int(treated.sum()),
        }
        self.results["att"] = result
        logger.info("ATT: %.4f", att)
        return result

    # ── CATE via Causal Forest (EconML) ─────────────────────────

    def cate_causal_forest(
        self,
        X: pd.DataFrame,
        outcome: np.ndarray,
        treatment: np.ndarray,
    ) -> dict:
        """
        Conditional Average Treatment Effect via Causal Forest.
        Identifies heterogeneous treatment effects across subgroups.
        """
        try:
            from econml.dml import CausalForestDML

            cf = CausalForestDML(
                model_y=GradientBoostingRegressor(n_estimators=100, max_depth=3),
                model_t=GradientBoostingClassifier(n_estimators=100, max_depth=3),
                n_estimators=200,
                random_state=self.random_state,
            )
            cf.fit(outcome, treatment, X=X)

            # Individual treatment effects
            cate = cf.effect(X)
            cate_intervals = cf.effect_interval(X, alpha=0.05)

            # ATE from CATE
            ate = float(np.mean(cate))
            ate_se = float(np.std(cate) / np.sqrt(len(cate)))

            result = {
                "method": "Causal Forest (EconML)",
                "ate": ate,
                "ate_se": ate_se,
                "cate_mean": float(np.mean(cate)),
                "cate_std": float(np.std(cate)),
                "cate_min": float(np.min(cate)),
                "cate_max": float(np.max(cate)),
                "cate_values": cate.flatten(),
                "cate_ci_low": cate_intervals[0].flatten(),
                "cate_ci_high": cate_intervals[1].flatten(),
                "feature_importances": dict(zip(
                    X.columns, cf.feature_importances_
                )) if hasattr(cf, "feature_importances_") else {},
            }
            self.results["causal_forest"] = result
            logger.info("Causal Forest ATE: %.4f (CATE std: %.4f)", ate, np.std(cate))
            return result

        except ImportError:
            logger.warning("econml not installed — skipping Causal Forest")
            return {"method": "Causal Forest", "error": "econml not installed"}

    # ── Subgroup Analysis ───────────────────────────────────────

    def subgroup_effects(
        self,
        X: pd.DataFrame,
        outcome: np.ndarray,
        treatment: np.ndarray,
        propensity: np.ndarray,
        subgroup_col: str,
    ) -> pd.DataFrame:
        """Estimate ATE within subgroups defined by a column."""
        results = []
        for group_val in sorted(X[subgroup_col].unique()):
            mask = X[subgroup_col] == group_val
            if mask.sum() < 10:
                continue

            sub_result = self.ate_ipw(
                outcome[mask], treatment[mask], propensity[mask]
            )
            sub_result["subgroup"] = f"{subgroup_col}={group_val}"
            sub_result["n"] = int(mask.sum())
            results.append(sub_result)

        return pd.DataFrame(results)

    # ── Bootstrap CI ────────────────────────────────────────────

    def _bootstrap_ci(
        self,
        outcome: np.ndarray,
        treatment: np.ndarray,
        propensity: np.ndarray,
        method: str = "ipw",
        trim: float = 0.05,
        n_bootstrap: int = 500,
    ) -> tuple[float, float]:
        """Bootstrap confidence interval for ATE."""
        rng = np.random.default_rng(self.random_state)
        estimates = []

        for _ in range(n_bootstrap):
            idx = rng.choice(len(outcome), size=len(outcome), replace=True)
            ps = np.clip(propensity[idx], trim, 1 - trim)
            t = treatment[idx]
            y = outcome[idx]

            w1 = t / ps
            w0 = (1 - t) / (1 - ps)

            if np.sum(w1) > 0 and np.sum(w0) > 0:
                y1 = np.sum(w1 * y) / np.sum(w1)
                y0 = np.sum(w0 * y) / np.sum(w0)
                estimates.append(y1 - y0)

        if not estimates:
            return 0.0, 0.0

        return float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))

    # ── Summary ─────────────────────────────────────────────────

    def summary(self) -> pd.DataFrame:
        """Return a summary table of all estimated effects."""
        rows = []
        for key, res in self.results.items():
            rows.append({
                "Method": res.get("method", key),
                "ATE": res.get("ate", res.get("att")),
                "CI Low": res.get("ci_95_low"),
                "CI High": res.get("ci_95_high"),
            })
        return pd.DataFrame(rows)

"""
PRAXIS — Causal Sensitivity Analysis & Validation
====================================================
Tests robustness of causal estimates to unmeasured confounding
and model specification. Implements Rosenbaum bounds, E-values,
placebo tests, and refutation checks.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import GradientBoostingClassifier

logger = logging.getLogger(__name__)


class CausalValidator:
    """Validate and stress-test causal treatment effect estimates."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    # ── E-value (Sensitivity to Unmeasured Confounding) ─────────

    @staticmethod
    def compute_evalue(risk_ratio: float) -> dict:
        """
        Compute E-value: the minimum strength of association an unmeasured
        confounder would need with both treatment and outcome to explain
        away the observed effect.

        E-value > 2 is generally considered robust.

        Args:
            risk_ratio: observed risk ratio (RR > 1 or < 1)
        """
        rr = max(risk_ratio, 1 / risk_ratio) if risk_ratio != 0 else 1.0
        e_value = rr + np.sqrt(rr * (rr - 1))

        return {
            "risk_ratio": float(risk_ratio),
            "e_value": float(e_value),
            "interpretation": (
                "Strong" if e_value > 3
                else "Moderate" if e_value > 2
                else "Weak — sensitive to confounding"
            ),
        }

    # ── Rosenbaum Bounds ────────────────────────────────────────

    @staticmethod
    def rosenbaum_bounds(
        outcome_treated: np.ndarray,
        outcome_control: np.ndarray,
        gamma_range: Optional[list[float]] = None,
    ) -> pd.DataFrame:
        """
        Rosenbaum sensitivity analysis: how much hidden bias (Gamma)
        would be needed to alter the significance of the treatment effect.

        Gamma = 1 means no hidden bias. Gamma = 2 means a confounder
        could double the odds of treatment.
        """
        if gamma_range is None:
            gamma_range = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]

        from scipy.stats import wilcoxon, mannwhitneyu

        results = []
        for gamma in gamma_range:
            # Under Gamma, treatment assignment odds could differ by factor gamma
            # Bounds on the p-value
            try:
                # Use rank-sum test as approximation
                stat, p_val = mannwhitneyu(outcome_treated, outcome_control, alternative="two-sided")

                # Adjusted p-value under Gamma (conservative approximation)
                adjusted_p = min(p_val * gamma, 1.0)

                results.append({
                    "gamma": gamma,
                    "p_value_unadjusted": float(p_val),
                    "p_value_adjusted": float(adjusted_p),
                    "significant_at_05": adjusted_p < 0.05,
                })
            except Exception:
                results.append({
                    "gamma": gamma,
                    "p_value_unadjusted": np.nan,
                    "p_value_adjusted": np.nan,
                    "significant_at_05": False,
                })

        df = pd.DataFrame(results)
        # Find critical Gamma
        sig = df[df["significant_at_05"]]
        critical_gamma = sig["gamma"].max() if not sig.empty else 1.0
        logger.info("Rosenbaum critical Gamma: %.2f", critical_gamma)
        return df

    # ── Placebo Test ────────────────────────────────────────────

    def placebo_test(
        self,
        X: pd.DataFrame,
        outcome: np.ndarray,
        treatment: np.ndarray,
        propensity: np.ndarray,
        n_placebos: int = 100,
    ) -> dict:
        """
        Placebo/falsification test: randomly permute treatment assignment
        and re-estimate ATE. The real ATE should be outside the null
        distribution of placebo ATEs.
        """
        rng = np.random.default_rng(self.random_state)

        # Real ATE (IPW)
        ps = np.clip(propensity, 0.05, 0.95)
        w1 = treatment / ps
        w0 = (1 - treatment) / (1 - ps)
        real_ate = np.sum(w1 * outcome) / np.sum(w1) - np.sum(w0 * outcome) / np.sum(w0)

        # Placebo ATEs
        placebo_ates = []
        for _ in range(n_placebos):
            fake_t = rng.permutation(treatment)
            fake_w1 = fake_t / ps
            fake_w0 = (1 - fake_t) / (1 - ps)
            if np.sum(fake_w1) > 0 and np.sum(fake_w0) > 0:
                fake_ate = (
                    np.sum(fake_w1 * outcome) / np.sum(fake_w1) -
                    np.sum(fake_w0 * outcome) / np.sum(fake_w0)
                )
                placebo_ates.append(fake_ate)

        placebo_ates = np.array(placebo_ates)
        p_value = float(np.mean(np.abs(placebo_ates) >= np.abs(real_ate)))

        result = {
            "real_ate": float(real_ate),
            "placebo_mean": float(np.mean(placebo_ates)),
            "placebo_std": float(np.std(placebo_ates)),
            "p_value": p_value,
            "significant": p_value < 0.05,
            "placebo_ates": placebo_ates,
        }

        logger.info(
            "Placebo test: real ATE=%.4f, placebo mean=%.4f (p=%.3f)",
            real_ate, np.mean(placebo_ates), p_value,
        )
        return result

    # ── Cross-Fit Validation ────────────────────────────────────

    def cross_fit_ate(
        self,
        X: pd.DataFrame,
        outcome: np.ndarray,
        treatment: np.ndarray,
        n_folds: int = 5,
    ) -> dict:
        """
        Cross-fitting: estimate propensity scores out-of-fold to avoid
        overfitting bias (DML-style).
        """
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=self.random_state)
        fold_ates = []

        for train_idx, test_idx in kf.split(X):
            # Fit propensity on train fold
            ps_model = GradientBoostingClassifier(
                n_estimators=100, max_depth=3, random_state=self.random_state
            )
            ps_model.fit(X.iloc[train_idx], treatment[train_idx])

            # Predict on test fold
            ps_test = np.clip(ps_model.predict_proba(X.iloc[test_idx])[:, 1], 0.05, 0.95)
            t_test = treatment[test_idx]
            y_test = outcome[test_idx]

            # IPW ATE on test fold
            w1 = t_test / ps_test
            w0 = (1 - t_test) / (1 - ps_test)
            if np.sum(w1) > 0 and np.sum(w0) > 0:
                ate = np.sum(w1 * y_test) / np.sum(w1) - np.sum(w0 * y_test) / np.sum(w0)
                fold_ates.append(ate)

        fold_ates = np.array(fold_ates)
        result = {
            "method": "Cross-fit IPW",
            "ate": float(np.mean(fold_ates)),
            "se": float(np.std(fold_ates)),
            "fold_ates": fold_ates.tolist(),
            "ci_95_low": float(np.mean(fold_ates) - 1.96 * np.std(fold_ates)),
            "ci_95_high": float(np.mean(fold_ates) + 1.96 * np.std(fold_ates)),
        }
        logger.info(
            "Cross-fit ATE: %.4f +/- %.4f",
            result["ate"], result["se"],
        )
        return result

    # ── Negative Control Outcome ────────────────────────────────

    def negative_control(
        self,
        X: pd.DataFrame,
        negative_outcome: np.ndarray,
        treatment: np.ndarray,
        propensity: np.ndarray,
    ) -> dict:
        """
        Negative control test: estimate effect on an outcome that
        treatment should NOT affect. A significant effect suggests
        residual confounding.
        """
        ps = np.clip(propensity, 0.05, 0.95)
        w1 = treatment / ps
        w0 = (1 - treatment) / (1 - ps)

        ate = (
            np.sum(w1 * negative_outcome) / np.sum(w1) -
            np.sum(w0 * negative_outcome) / np.sum(w0)
        )

        result = {
            "test": "Negative Control",
            "ate_on_negative_outcome": float(ate),
            "interpretation": (
                "PASS — no effect on negative control"
                if abs(ate) < 0.05
                else "WARNING — possible residual confounding"
            ),
        }
        logger.info("Negative control ATE: %.4f — %s", ate, result["interpretation"])
        return result

    # ── Full Validation Suite ───────────────────────────────────

    def run_all(
        self,
        X: pd.DataFrame,
        outcome: np.ndarray,
        treatment: np.ndarray,
        propensity: np.ndarray,
    ) -> dict:
        """Run all validation checks."""
        results = {}

        # E-value
        treated_risk = outcome[treatment == 1].mean()
        control_risk = outcome[treatment == 0].mean()
        rr = treated_risk / max(control_risk, 0.001)
        results["e_value"] = self.compute_evalue(rr)

        # Rosenbaum bounds
        results["rosenbaum"] = self.rosenbaum_bounds(
            outcome[treatment == 1], outcome[treatment == 0]
        )

        # Placebo test
        results["placebo"] = self.placebo_test(X, outcome, treatment, propensity)

        # Cross-fit
        results["cross_fit"] = self.cross_fit_ate(X, outcome, treatment)

        return results

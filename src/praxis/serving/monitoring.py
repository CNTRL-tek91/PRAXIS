"""
PRAXIS — Monitoring & Data Drift Detection
=============================================
Tracks prediction distributions over time and detects feature/concept
drift using statistical tests. Alerts when model performance may degrade.
"""

import logging
import time
from collections import deque
from typing import Optional

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


class PredictionMonitor:
    """Track prediction distributions and detect drift."""

    def __init__(self, window_size: int = 1000, alert_threshold: float = 0.05):
        self.window_size = window_size
        self.alert_threshold = alert_threshold

        # Rolling windows
        self.mortality_probs = deque(maxlen=window_size)
        self.readmission_probs = deque(maxlen=window_size)
        self.los_predictions = deque(maxlen=window_size)
        self.inference_times = deque(maxlen=window_size)

        # Reference distributions (from training/validation)
        self.reference_mortality: Optional[np.ndarray] = None
        self.reference_readmission: Optional[np.ndarray] = None
        self.reference_los: Optional[np.ndarray] = None

        # Alert history
        self.alerts: list[dict] = []
        self.total_predictions = 0

    def set_reference(
        self,
        mortality_probs: np.ndarray,
        readmission_probs: Optional[np.ndarray] = None,
        los_values: Optional[np.ndarray] = None,
    ):
        """Set reference distributions from training/validation data."""
        self.reference_mortality = mortality_probs
        self.reference_readmission = readmission_probs
        self.reference_los = los_values
        logger.info("Reference distributions set (n=%d)", len(mortality_probs))

    def log_prediction(
        self,
        mortality_prob: float,
        readmission_prob: float,
        los_pred: float,
        inference_ms: float,
    ):
        """Log a single prediction for monitoring."""
        self.mortality_probs.append(mortality_prob)
        self.readmission_probs.append(readmission_prob)
        self.los_predictions.append(los_pred)
        self.inference_times.append(inference_ms)
        self.total_predictions += 1

        # Check drift periodically
        if self.total_predictions % 100 == 0:
            self.check_drift()

    def check_drift(self) -> list[dict]:
        """Run drift detection tests."""
        alerts = []

        if len(self.mortality_probs) < 50:
            return alerts

        current = np.array(self.mortality_probs)

        # 1. Prediction distribution drift (KS test vs reference)
        if self.reference_mortality is not None:
            ks_stat, ks_p = stats.ks_2samp(current, self.reference_mortality)
            if ks_p < self.alert_threshold:
                alert = {
                    "type": "prediction_drift",
                    "target": "mortality",
                    "test": "KS",
                    "statistic": round(float(ks_stat), 4),
                    "p_value": round(float(ks_p), 6),
                    "timestamp": time.time(),
                    "n_predictions": self.total_predictions,
                }
                alerts.append(alert)
                logger.warning("DRIFT ALERT: Mortality distribution shift (KS p=%.4f)", ks_p)

        # 2. Mean shift detection
        if self.reference_mortality is not None:
            ref_mean = self.reference_mortality.mean()
            cur_mean = current.mean()
            relative_shift = abs(cur_mean - ref_mean) / max(ref_mean, 0.001)

            if relative_shift > 0.2:  # >20% shift
                alert = {
                    "type": "mean_shift",
                    "target": "mortality",
                    "reference_mean": round(float(ref_mean), 4),
                    "current_mean": round(float(cur_mean), 4),
                    "relative_shift": round(float(relative_shift), 4),
                    "timestamp": time.time(),
                }
                alerts.append(alert)
                logger.warning("DRIFT ALERT: Mortality mean shifted %.1f%%", relative_shift * 100)

        # 3. Inference latency anomaly
        latencies = np.array(self.inference_times)
        p95 = np.percentile(latencies, 95)
        if p95 > 500:  # >500ms is concerning
            alert = {
                "type": "latency_anomaly",
                "p95_ms": round(float(p95), 1),
                "mean_ms": round(float(latencies.mean()), 1),
                "timestamp": time.time(),
            }
            alerts.append(alert)
            logger.warning("LATENCY ALERT: P95 = %.1f ms", p95)

        self.alerts.extend(alerts)
        return alerts

    def get_dashboard_metrics(self) -> dict:
        """Return current monitoring metrics for a dashboard."""
        mortality = np.array(self.mortality_probs) if self.mortality_probs else np.array([])
        latencies = np.array(self.inference_times) if self.inference_times else np.array([])

        return {
            "total_predictions": self.total_predictions,
            "window_size": len(self.mortality_probs),
            "mortality": {
                "mean": round(float(mortality.mean()), 4) if len(mortality) > 0 else None,
                "std": round(float(mortality.std()), 4) if len(mortality) > 0 else None,
                "p25": round(float(np.percentile(mortality, 25)), 4) if len(mortality) > 0 else None,
                "p75": round(float(np.percentile(mortality, 75)), 4) if len(mortality) > 0 else None,
            },
            "latency": {
                "mean_ms": round(float(latencies.mean()), 1) if len(latencies) > 0 else None,
                "p50_ms": round(float(np.percentile(latencies, 50)), 1) if len(latencies) > 0 else None,
                "p95_ms": round(float(np.percentile(latencies, 95)), 1) if len(latencies) > 0 else None,
                "p99_ms": round(float(np.percentile(latencies, 99)), 1) if len(latencies) > 0 else None,
            },
            "alerts": {
                "total": len(self.alerts),
                "recent": self.alerts[-5:] if self.alerts else [],
            },
        }


class FeatureDriftDetector:
    """Detect drift in input feature distributions."""

    def __init__(self, alert_threshold: float = 0.01):
        self.alert_threshold = alert_threshold
        self.reference_stats: dict[str, dict] = {}

    def set_reference(self, feature_name: str, values: np.ndarray):
        """Store reference statistics for a feature."""
        self.reference_stats[feature_name] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "values": values,
        }

    def check_feature(self, feature_name: str, current_values: np.ndarray) -> Optional[dict]:
        """Check a single feature for drift."""
        if feature_name not in self.reference_stats:
            return None

        ref = self.reference_stats[feature_name]
        ks_stat, ks_p = stats.ks_2samp(ref["values"], current_values)

        if ks_p < self.alert_threshold:
            return {
                "feature": feature_name,
                "test": "KS",
                "statistic": round(float(ks_stat), 4),
                "p_value": round(float(ks_p), 6),
                "ref_mean": ref["mean"],
                "current_mean": round(float(np.mean(current_values)), 4),
            }
        return None

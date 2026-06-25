"""Phase 5 serving smoke test."""
import sys
sys.path.insert(0, "src")

from praxis.serving.api import app, PredictionRequest, PredictionResponse
from praxis.serving.monitoring import PredictionMonitor, FeatureDriftDetector
from praxis.serving.explainability import SHAPExplainer
print("All serving imports OK")

# Test monitor
m = PredictionMonitor()
m.log_prediction(0.3, 0.1, 5.0, 12.5)
m.log_prediction(0.7, 0.2, 8.0, 15.0)
m.log_prediction(0.5, 0.15, 6.0, 10.0)
d = m.get_dashboard_metrics()
print(f"Monitor: {d['total_predictions']} predictions")
print(f"  Mortality mean: {d['mortality']['mean']}")
print(f"  Latency p50: {d['latency']['p50_ms']}ms")

# Test explainer (permutation fallback, no SHAP needed)
import numpy as np
explainer = SHAPExplainer()
X_bg = np.random.randn(50, 5)
explainer.fit(
    model_fn=lambda x: x @ np.array([0.5, -0.3, 0.8, 0.1, -0.2]),
    X_background=X_bg,
    feature_names=["glucose", "creatinine", "heart_rate", "bun", "sodium"],
)
result = explainer.explain_single(np.array([1.2, 2.5, 110, 30, 135.0]))
print(f"\nExplainability test:")
print(f"  Base: {result['base_value']:.3f}, Prediction: {result['prediction']:.3f}")
for c in result["top_contributions"][:3]:
    print(f"  {c['feature']}: SHAP={c['shap_value']:.4f} ({c['direction']})")

# Test FastAPI schemas
req = PredictionRequest(
    feature_ids=[0, 5, 15], values=[1.2, 12.5, 85.0], time_hours=[0.0, 1.5, 2.0]
)
print(f"\nAPI schema validation: {req.model_dump()}")
print("Phase 5 smoke test PASSED")

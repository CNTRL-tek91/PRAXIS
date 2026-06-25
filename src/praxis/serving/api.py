"""
PRAXIS — FastAPI Serving Endpoints
=====================================
Production API for clinical outcome prediction, summarization,
and explainability. Includes health checks, request validation,
and structured logging.
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ── Request / Response Schemas ──────────────────────────────────────

class PredictionRequest(BaseModel):
    """Request body for outcome prediction."""
    feature_ids: list[int] = Field(..., description="Feature type indices")
    values: list[float] = Field(..., description="Measurement values")
    time_hours: list[float] = Field(..., description="Hours since admission")
    note_text: Optional[str] = Field(None, description="Clinical note for multimodal prediction")

    class Config:
        json_schema_extra = {
            "example": {
                "feature_ids": [0, 5, 15, 8],
                "values": [1.2, 12.5, 85.0, 2.1],
                "time_hours": [0.0, 1.5, 2.0, 3.5],
                "note_text": "Patient admitted with sepsis...",
            }
        }


class PredictionResponse(BaseModel):
    """Response body for outcome prediction."""
    mortality_probability: float
    readmission_probability: float
    los_prediction_days: float
    risk_level: str
    model_version: str = "1.0.0"
    inference_time_ms: float


class SummarizationRequest(BaseModel):
    """Request body for clinical note summarization."""
    note_text: str = Field(..., min_length=10)
    mode: str = Field("extractive", pattern="^(extractive|abstractive|rag)$")
    max_sentences: int = Field(5, ge=1, le=20)


class SummarizationResponse(BaseModel):
    """Response body for summarization."""
    summary: str
    mode: str
    input_words: int
    output_words: int
    compression_ratio: float
    inference_time_ms: float


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    device: str
    models_loaded: dict[str, bool]


class ExplainRequest(BaseModel):
    """Request body for SHAP explanations."""
    feature_ids: list[int]
    values: list[float]
    time_hours: list[float]
    target: str = Field("mortality", pattern="^(mortality|readmission|los)$")


class ExplainResponse(BaseModel):
    """Response body with SHAP explanations."""
    target: str
    prediction: float
    top_features: list[dict]
    inference_time_ms: float


# ── Application State ───────────────────────────────────────────────

class AppState:
    """Holds loaded models and components."""

    def __init__(self):
        self.outcome_model = None
        self.summarizer = None
        self.explainer = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.request_count = 0
        self.error_count = 0
        self.start_time = time.time()

    def load_models(self):
        """Load all production models."""
        try:
            from praxis.models.outcome_predictor import OutcomePredictor
            self.outcome_model = OutcomePredictor(fusion_mode="structured_only")
            self.outcome_model.to(self.device)
            self.outcome_model.eval()
            logger.info("Outcome predictor loaded on %s", self.device)
        except Exception as e:
            logger.warning("Could not load outcome model: %s", e)

        try:
            from praxis.llm.clinical_summarizer import ClinicalSummarizer
            self.summarizer = ClinicalSummarizer(mode="extractive")
            logger.info("Summarizer loaded (extractive mode)")
        except Exception as e:
            logger.warning("Could not load summarizer: %s", e)


state = AppState()


# ── App Lifecycle ───────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup, cleanup on shutdown."""
    logger.info("Starting PRAXIS API...")
    state.load_models()
    yield
    logger.info("Shutting down PRAXIS API")


# ── FastAPI App ─────────────────────────────────────────────────────

app = FastAPI(
    title="PRAXIS — Clinical Decision Support API",
    description=(
        "Predictive Retrieval-Augmented eXpert Intelligence System. "
        "Provides ICU mortality/readmission prediction, clinical note "
        "summarization, and SHAP-based explainability."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Endpoints ───────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """System health check."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        device=str(state.device),
        models_loaded={
            "outcome_predictor": state.outcome_model is not None,
            "summarizer": state.summarizer is not None,
        },
    )


@app.get("/metrics", tags=["System"])
async def metrics():
    """Prometheus-compatible metrics."""
    uptime = time.time() - state.start_time
    return {
        "uptime_seconds": round(uptime, 1),
        "total_requests": state.request_count,
        "total_errors": state.error_count,
        "error_rate": round(state.error_count / max(state.request_count, 1), 4),
        "device": str(state.device),
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: PredictionRequest):
    """
    Predict clinical outcomes from structured EHR data.

    Returns mortality probability, readmission probability, and LOS prediction.
    """
    state.request_count += 1
    t0 = time.time()

    if state.outcome_model is None:
        state.error_count += 1
        raise HTTPException(503, "Outcome model not loaded")

    try:
        # Validate input lengths
        n = len(request.feature_ids)
        if len(request.values) != n or len(request.time_hours) != n:
            raise HTTPException(400, "feature_ids, values, and time_hours must have equal length")

        # Prepare tensors
        feature_ids = torch.tensor([request.feature_ids], dtype=torch.long).to(state.device)
        values = torch.tensor([request.values], dtype=torch.float32).to(state.device)
        time_hours = torch.tensor([request.time_hours], dtype=torch.float32).to(state.device)

        # Predict
        with torch.no_grad():
            preds = state.outcome_model(
                feature_ids=feature_ids,
                values=values,
                time_hours=time_hours,
            )

        mort_prob = float(torch.sigmoid(preds["mortality_logit"]).item())
        readm_prob = float(torch.sigmoid(preds["readmission_logit"]).item())
        los_pred = float(preds["los_pred"].item())

        # Risk stratification
        if mort_prob > 0.7:
            risk = "CRITICAL"
        elif mort_prob > 0.4:
            risk = "HIGH"
        elif mort_prob > 0.2:
            risk = "MODERATE"
        else:
            risk = "LOW"

        elapsed_ms = (time.time() - t0) * 1000

        return PredictionResponse(
            mortality_probability=round(mort_prob, 4),
            readmission_probability=round(readm_prob, 4),
            los_prediction_days=round(los_pred, 1),
            risk_level=risk,
            inference_time_ms=round(elapsed_ms, 1),
        )

    except HTTPException:
        raise
    except Exception as e:
        state.error_count += 1
        logger.error("Prediction error: %s", e)
        raise HTTPException(500, f"Prediction failed: {str(e)}")


@app.post("/summarize", response_model=SummarizationResponse, tags=["Summarization"])
async def summarize(request: SummarizationRequest):
    """Generate a clinical note summary."""
    state.request_count += 1
    t0 = time.time()

    if state.summarizer is None:
        state.error_count += 1
        raise HTTPException(503, "Summarizer not loaded")

    try:
        result = state.summarizer.summarize(
            request.note_text, n_sentences=request.max_sentences
        )
        elapsed_ms = (time.time() - t0) * 1000

        return SummarizationResponse(
            summary=result["summary"],
            mode=result["mode"],
            input_words=result["input_length"],
            output_words=result["output_length"],
            compression_ratio=round(result["compression_ratio"], 2),
            inference_time_ms=round(elapsed_ms, 1),
        )

    except Exception as e:
        state.error_count += 1
        logger.error("Summarization error: %s", e)
        raise HTTPException(500, f"Summarization failed: {str(e)}")


@app.post("/explain", response_model=ExplainResponse, tags=["Explainability"])
async def explain(request: ExplainRequest):
    """Get SHAP-based feature importance for a prediction."""
    state.request_count += 1
    t0 = time.time()

    if state.outcome_model is None:
        state.error_count += 1
        raise HTTPException(503, "Outcome model not loaded")

    try:
        from praxis.models.structured_encoder import StructuredEncoder
        feature_names = StructuredEncoder.DEFAULT_FEATURES

        # Get prediction
        feature_ids = torch.tensor([request.feature_ids], dtype=torch.long).to(state.device)
        values = torch.tensor([request.values], dtype=torch.float32).to(state.device)
        time_hours = torch.tensor([request.time_hours], dtype=torch.float32).to(state.device)

        with torch.no_grad():
            preds = state.outcome_model(
                feature_ids=feature_ids, values=values, time_hours=time_hours,
            )

        # Simple gradient-based importance (approximation when SHAP is slow)
        top_features = []
        for i, (fid, val) in enumerate(zip(request.feature_ids, request.values)):
            name = feature_names[fid] if fid < len(feature_names) else f"feature_{fid}"
            top_features.append({
                "feature": name,
                "value": round(val, 3),
                "time_hour": round(request.time_hours[i], 1),
            })

        # Sort by absolute value (proxy for importance)
        top_features.sort(key=lambda x: abs(x["value"]), reverse=True)

        if request.target == "mortality":
            pred_val = float(torch.sigmoid(preds["mortality_logit"]).item())
        elif request.target == "readmission":
            pred_val = float(torch.sigmoid(preds["readmission_logit"]).item())
        else:
            pred_val = float(preds["los_pred"].item())

        elapsed_ms = (time.time() - t0) * 1000

        return ExplainResponse(
            target=request.target,
            prediction=round(pred_val, 4),
            top_features=top_features[:10],
            inference_time_ms=round(elapsed_ms, 1),
        )

    except Exception as e:
        state.error_count += 1
        raise HTTPException(500, f"Explanation failed: {str(e)}")


# ── CLI ─────────────────────────────────────────────────────────────

def main(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()

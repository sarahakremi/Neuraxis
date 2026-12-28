"""Step 7 - Serving: REST API for the decision-support tool.

Run:  uvicorn api.app:app --reload      then open http://127.0.0.1:8000/docs
"""
from typing import Dict, List, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.service import InvalidInputError, PredictionService

app = FastAPI(
    title="Neuraxis - Breast cancer decision support",
    description="Ensemble of 3 ANNs (prudence rule) that classifies FNA samples as benign or malignant. "
                "Two modes: 'balanced' (threshold 0.5) and 'screening' (high recall, DSO3). "
                "Uncertain cases (0.3 < p < 0.7) are flagged for the cytopathologist. "
                "Decision support only: the final diagnosis belongs to the physician.",
    version="2.0",
)

_service = None


def get_service():
    global _service
    if _service is None:
        _service = PredictionService()
    return _service


class Sample(BaseModel):
    features: Dict[str, float] = Field(..., description="the 30 WDBC features of one sample")
    mode: Literal["balanced", "screening"] = "balanced"


class Batch(BaseModel):
    samples: List[Sample]
    mode: Literal["balanced", "screening"] = "balanced"


@app.get("/health")
def health():
    try:
        return {"status": "ok", "model_version": get_service().version}
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/model-info")
def model_info():
    meta = get_service().meta
    return {k: meta[k] for k in ("version", "model", "params", "decision", "metrics", "n_runs", "features")}


@app.post("/predict")
def predict(sample: Sample):
    try:
        return get_service().predict([sample.features], mode=sample.mode)[0]
    except InvalidInputError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/predict/batch")
def predict_batch(batch: Batch):
    try:
        return get_service().predict([s.features for s in batch.samples], mode=batch.mode)
    except InvalidInputError as e:
        raise HTTPException(status_code=422, detail=str(e))

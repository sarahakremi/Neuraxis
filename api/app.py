"""Step 7 - Serving: REST API for the decision-support tool.

Run:  uvicorn api.app:app --reload      then open http://127.0.0.1:8000/docs

Security (DevSecOps):
- API key: if the environment variable NEURAXIS_API_KEY is set, every request except /health
  must send the header  X-API-Key: <key>
- rate limit: at most NEURAXIS_RATE_LIMIT requests per minute and per client (default 60)
- strict input validation (Pydantic + 30 features checked by the service)
- no patient data in the logs: only the route, the status code and the duration
"""
import hmac
import logging
import os
import time
from collections import defaultdict, deque
from typing import Dict, List, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from src.service import InvalidInputError, PredictionService

logger = logging.getLogger("neuraxis.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = FastAPI(
    title="Neuraxis - Breast cancer decision support",
    description="Ensemble of 3 ANNs (prudence rule) that classifies FNA samples as benign or malignant. "
                "Two modes: 'balanced' (threshold 0.5) and 'screening' (high recall, DSO3). "
                "Uncertain cases (0.3 < p < 0.7) are flagged for the cytopathologist. "
                "Decision support only: the final diagnosis belongs to the physician.",
    version="2.1",
)

_service = None
MAX_BATCH = 500


def get_service():
    global _service
    if _service is None:
        _service = PredictionService()
    return _service


# ---------- security: API key ----------
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def check_api_key(key: str = Depends(api_key_header)):
    expected = os.environ.get("NEURAXIS_API_KEY")
    if not expected:              # no key configured (local development)
        return
    if key is None or not hmac.compare_digest(key, expected):
        raise HTTPException(status_code=401, detail="missing or invalid API key")


# ---------- security: rate limit (in memory, per client) ----------
_calls = defaultdict(deque)


def rate_limit(request: Request):
    limit = int(os.environ.get("NEURAXIS_RATE_LIMIT", "60"))
    client = request.client.host if request.client else "unknown"
    now = time.monotonic()
    calls = _calls[client]
    while calls and now - calls[0] > 60:
        calls.popleft()
    if len(calls) >= limit:
        raise HTTPException(status_code=429, detail="too many requests, try again in a minute")
    calls.append(now)


# ---------- logs without patient data ----------
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    logger.info("%s %s -> %s (%.1f ms)", request.method, request.url.path, response.status_code,
                (time.perf_counter() - start) * 1000)
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


class Sample(BaseModel):
    features: Dict[str, float] = Field(..., description="the 30 WDBC features of one sample")
    mode: Literal["balanced", "screening"] = "balanced"


class Batch(BaseModel):
    samples: List[Sample] = Field(..., max_length=MAX_BATCH)
    mode: Literal["balanced", "screening"] = "balanced"


PROTECTED = [Depends(check_api_key), Depends(rate_limit)]


@app.get("/health")
def health():
    try:
        return {"status": "ok", "model_version": get_service().version}
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


@app.get("/model-info", dependencies=PROTECTED)
def model_info():
    meta = get_service().meta
    return {k: meta[k] for k in ("version", "model", "params", "decision", "metrics", "n_runs", "features")}


@app.post("/predict", dependencies=PROTECTED)
def predict(sample: Sample):
    try:
        return get_service().predict([sample.features], mode=sample.mode)[0]
    except InvalidInputError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


@app.post("/predict/batch", dependencies=PROTECTED)
def predict_batch(batch: Batch):
    try:
        return get_service().predict([s.features for s in batch.samples], mode=batch.mode)
    except InvalidInputError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

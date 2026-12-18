"""FastAPI service that scores card transactions for fraud.

Run locally:   uvicorn app.main:app --reload
Docs:          http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, create_model

MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).resolve().parents[1] / "models" / "model.joblib"))
API_VERSION = "1.0.0"
_state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Run `python -m src.train` first.")
    _state["bundle"] = joblib.load(MODEL_PATH)
    yield
    _state.clear()


app = FastAPI(title="Credit Card Fraud API", version=API_VERSION, lifespan=lifespan,
              description="Scores card transactions and flags the ones worth reviewing. "
                          "The alert threshold minimises expected cost. Educational demo.")

# V1..V28 are the dataset's anonymised components; NaN and infinity are rejected
Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(extra="forbid"),
    **{f"V{i}": (float, Field(..., allow_inf_nan=False)) for i in range(1, 29)},
    Amount=(float, Field(..., ge=0, allow_inf_nan=False, description="Transaction amount in EUR")),
)


class Score(BaseModel):
    fraud_score: float = Field(description="Ranking score from 0 to 1, not a calibrated probability")
    flagged: bool
    threshold: float


class Batch(BaseModel):
    transactions: list[Transaction] = Field(..., min_length=1, max_length=1000)


def _score(items: list) -> list[Score]:
    b = _state["bundle"]
    X = pd.DataFrame([t.model_dump() for t in items])[b["features"]]
    return [Score(fraud_score=round(float(p), 4), flagged=bool(p >= b["threshold"]),
                  threshold=round(b["threshold"], 4))
            for p in b["pipeline"].predict_proba(X)[:, 1]]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "bundle" in _state, "version": API_VERSION}


@app.get("/model-info")
def model_info() -> dict:
    b = _state["bundle"]
    return {"model": b["model_name"], "threshold": b["threshold"], "test_metrics": b["test_metrics"]}


@app.post("/score", response_model=Score)
def score(tx: Transaction) -> Score:
    return _score([tx])[0]


@app.post("/score/batch", response_model=list[Score])
def score_batch(batch: Batch) -> list[Score]:
    return _score(batch.transactions)

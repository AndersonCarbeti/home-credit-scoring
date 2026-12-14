"""Credit scoring API.

Run from the repository root::

    uvicorn api.main:app --reload

Environment variables:

- ``MODEL_DIR``: folder with ``model.joblib`` and ``model_card.json`` (default ``models/``);
- ``DEMO_CLIENTS_PATH``: parquet file of known clients for the ``/clients`` routes
  (default ``data/processed/demo_clients.parquet``, written by the training script).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.home_credit.predict import PROJECT_ROOT, clean_record, get_model

DEFAULT_DEMO_CLIENTS = PROJECT_ROOT / "data" / "processed" / "demo_clients.parquet"
ID_COL = "SK_ID_CURR"

app = FastAPI(
    title="Home Credit scoring API",
    description="Probability of default and credit decision for a loan application.",
    version="2.0.0",
)


class ScoreRequest(BaseModel):
    """Features of one client. Missing features are treated as unknown values."""

    features: dict[str, float | None] = Field(
        ..., examples=[{"EXT_SOURCE_2": 0.55, "AMT_CREDIT": 450000.0}]
    )


class BatchRequest(BaseModel):
    """Several clients scored in one call."""

    clients: list[ScoreRequest] = Field(..., min_length=1, max_length=1000)


class ScoreResponse(BaseModel):
    """Credit decision for one client."""

    probability_of_default: float = Field(..., ge=0, le=1)
    threshold: float
    decision: str = Field(..., description="APPROVED or REFUSED")
    predicted_default: int = Field(..., description="1 if the probability >= threshold")


class ClientScoreResponse(ScoreResponse):
    """Credit decision for a known client."""

    client_id: int


@lru_cache(maxsize=1)
def demo_clients() -> pd.DataFrame:
    """Known clients, indexed by ``SK_ID_CURR`` (empty if the file does not exist)."""
    path = Path(os.getenv("DEMO_CLIENTS_PATH", str(DEFAULT_DEMO_CLIENTS)))
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path).set_index(ID_COL)


def _client_row(client_id: int) -> pd.Series:
    clients = demo_clients()
    if clients.empty or client_id not in clients.index:
        raise HTTPException(status_code=404, detail=f"Client {client_id} not found")
    return clients.loc[client_id]


@app.get("/health")
def health() -> dict:
    """Liveness check that also confirms the model loads."""
    model = get_model()
    return {"status": "ok", "model": model.name}


@app.get("/model-info")
def model_info() -> dict:
    """Model name, threshold, business costs, holdout metrics and feature list."""
    card = get_model().card
    keys = ["model", "threshold", "cost_fn", "cost_fp", "trained_on", "holdout", "versions"]
    return {
        **{k: card.get(k) for k in keys},
        "n_features": len(card["features"]),
        "features": card["features"],
    }


@app.post("/predict", response_model=ScoreResponse)
def predict(request: ScoreRequest) -> dict:
    """Score one client from its features."""
    try:
        return get_model().score([request.features])[0]
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err


@app.post("/predict-batch", response_model=list[ScoreResponse])
def predict_batch(request: BatchRequest) -> list[dict]:
    """Score several clients in one call."""
    try:
        return get_model().score([c.features for c in request.clients])
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err


@app.get("/clients")
def list_clients(limit: int = 100) -> list[int]:
    """Identifiers of the known clients."""
    return [int(i) for i in demo_clients().index[:limit]]


@app.get("/clients/{client_id}")
def client_features(client_id: int) -> dict:
    """Features of a known client (unknown values as null)."""
    return clean_record(_client_row(client_id).to_dict())


@app.get("/clients/{client_id}/predict", response_model=ClientScoreResponse)
def predict_client(client_id: int) -> dict:
    """Score a known client by its identifier."""
    model = get_model()
    row = _client_row(client_id)
    frame = row.reindex(model.features).to_frame().T.astype(np.float32)
    proba = model.predict_proba(frame)[0]
    return {"client_id": client_id, **model.decide(proba)}


@app.get("/clients/{client_id}/explain")
def explain_client(client_id: int, top_n: int = 10) -> list[dict]:
    """Features that push the score of a known client up or down the most."""
    model = get_model()
    row = _client_row(client_id)
    frame = row.reindex(model.features).to_frame().T.astype(np.float32)
    return model.explain(frame, top_n=top_n)

"""Fixtures: a small model trained on synthetic data, saved in the project's format.

The tests never need the Kaggle data, which cannot be redistributed.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

FEATURES = ["EXT_SOURCE_2", "EXT_SOURCE_3", "AMT_CREDIT", "DAYS_BIRTH"]
THRESHOLD = 0.5


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    """Write ``model.joblib``, ``model_card.json`` and demo clients to a temp folder."""
    folder = tmp_path_factory.mktemp("model")
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(500, len(FEATURES))), columns=FEATURES)
    y = (X["EXT_SOURCE_2"] + rng.normal(scale=0.5, size=500) < 0).astype(int)
    pipe = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("model", LogisticRegression())]
    ).fit(X, y)
    joblib.dump(pipe, folder / "model.joblib")
    card = {
        "model": "Test model",
        "threshold": THRESHOLD,
        "cost_fn": 10.0,
        "cost_fp": 1.0,
        "features": FEATURES,
        "holdout": {},
        "versions": {},
        "trained_on": "2026-01-01",
    }
    (folder / "model_card.json").write_text(json.dumps(card))
    demo = X.head(5).assign(SK_ID_CURR=[100001, 100002, 100003, 100004, 100005])
    demo.loc[0, "EXT_SOURCE_3"] = np.nan
    demo.to_parquet(folder / "demo_clients.parquet", index=False)
    return folder


@pytest.fixture()
def client(artifacts, monkeypatch):
    """API client wired to the synthetic model."""
    monkeypatch.setenv("MODEL_DIR", str(artifacts))
    monkeypatch.setenv("DEMO_CLIENTS_PATH", str(artifacts / "demo_clients.parquet"))
    from api import main
    from src.home_credit import predict

    predict.get_model.cache_clear()
    main.demo_clients.cache_clear()
    yield TestClient(main.app)
    predict.get_model.cache_clear()
    main.demo_clients.cache_clear()

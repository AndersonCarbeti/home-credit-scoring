"""Tests of the scoring API on a synthetic model."""

from __future__ import annotations

import pytest

from tests.conftest import FEATURES, THRESHOLD

GOOD = {"EXT_SOURCE_2": 3.0, "EXT_SOURCE_3": 0.0, "AMT_CREDIT": 0.0, "DAYS_BIRTH": 0.0}
RISKY = {"EXT_SOURCE_2": -3.0, "EXT_SOURCE_3": 0.0, "AMT_CREDIT": 0.0, "DAYS_BIRTH": 0.0}


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": "Test model"}


def test_model_info_matches_model_card(client):
    info = client.get("/model-info").json()
    assert info["threshold"] == THRESHOLD
    assert info["features"] == FEATURES
    assert info["n_features"] == len(FEATURES)
    assert (info["cost_fn"], info["cost_fp"]) == (10.0, 1.0)


@pytest.mark.parametrize(("features", "decision"), [(GOOD, "APPROVED"), (RISKY, "REFUSED")])
def test_predict_decision(client, features, decision):
    body = client.post("/predict", json={"features": features}).json()
    assert body["decision"] == decision
    assert 0 <= body["probability_of_default"] <= 1
    assert body["predicted_default"] == int(body["probability_of_default"] >= THRESHOLD)
    assert body["threshold"] == THRESHOLD


def test_predict_accepts_missing_features(client):
    response = client.post("/predict", json={"features": {"EXT_SOURCE_2": 1.0}})
    assert response.status_code == 200


def test_predict_accepts_null_values(client):
    response = client.post("/predict", json={"features": {**GOOD, "AMT_CREDIT": None}})
    assert response.status_code == 200


def test_predict_rejects_unknown_feature(client):
    response = client.post("/predict", json={"features": {**GOOD, "NOT_A_FEATURE": 1.0}})
    assert response.status_code == 422
    assert "NOT_A_FEATURE" in response.json()["detail"]


def test_predict_rejects_non_numeric_value(client):
    response = client.post("/predict", json={"features": {"EXT_SOURCE_2": "high"}})
    assert response.status_code == 422


def test_predict_batch_keeps_order(client):
    payload = {"clients": [{"features": GOOD}, {"features": RISKY}]}
    body = client.post("/predict-batch", json=payload).json()
    assert [b["decision"] for b in body] == ["APPROVED", "REFUSED"]


def test_predict_batch_rejects_empty_list(client):
    assert client.post("/predict-batch", json={"clients": []}).status_code == 422


def test_list_clients(client):
    assert client.get("/clients").json() == [100001, 100002, 100003, 100004, 100005]


def test_client_features_are_json_safe(client):
    body = client.get("/clients/100001").json()
    assert set(body) == set(FEATURES)
    assert body["EXT_SOURCE_3"] is None


def test_predict_known_client_matches_predict(client):
    features = client.get("/clients/100002").json()
    by_id = client.get("/clients/100002/predict").json()
    direct = client.post("/predict", json={"features": features}).json()
    assert by_id["client_id"] == 100002
    assert by_id["probability_of_default"] == direct["probability_of_default"]


def test_unknown_client_returns_404(client):
    assert client.get("/clients/999999/predict").status_code == 404


def test_explain_known_client(client):
    body = client.get("/clients/100002/explain?top_n=3").json()
    assert len(body) == 3
    assert {"feature", "value", "contribution"} <= set(body[0])
    assert abs(body[0]["contribution"]) >= abs(body[-1]["contribution"])

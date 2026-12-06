"""Runs against the committed artifacts (the deployed app reads the same files)."""
from fastapi.testclient import TestClient

from api.main import app, scores

client = TestClient(app)
NEW = {"recency_days": 30, "tenure_days": 200, "frequency": 2, "monetary": 300, "avg_order_value": 150}


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_known_customer_and_404():
    cid = scores().index[0]
    body = client.get(f"/customers/{cid}").json()
    assert 0 <= body["p_return_180d"] <= 1 and body["clv_6m_brl"] >= 0 and body["reasons"]
    assert client.get("/customers/does-not-exist").status_code == 404


def test_score_validates_and_returns_probability():
    p = client.post("/score", json=NEW).json()["p_return_180d"]
    assert 0 < p < 1
    assert client.post("/score", json={**NEW, "recency_days": -5}).status_code == 422
    assert client.post("/score", json={**NEW, "avg_review": 9}).status_code == 422

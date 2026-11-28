import pytest
from fastapi.testclient import TestClient

from scopilot.api import app


@pytest.fixture(scope="module")
def client(copilot):
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["series"] == 120 and body["llm_mode"] == "offline-heuristic"


def test_forecast_endpoint(client):
    r = client.post("/forecast", json={"sku_id": "SKU-07", "store_id": 2, "horizon_days": 21, "model": "ets"})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "ets" and len(body["points"]) == 21
    assert all(p["p10"] <= p["p50"] <= p["p90"] for p in body["points"])


def test_forecast_with_promo_increases_units(client):
    base = client.post("/forecast", json={"sku_id": "SKU-07", "store_id": 2, "model": "gbm"}).json()
    promo = client.post(
        "/forecast",
        json={"sku_id": "SKU-07", "store_id": 2, "promo": {"discount_pct": 25, "start_offset": 0, "days": 7}},
    ).json()
    assert promo["total_p50"] > base["total_p50"] and promo["promo_days"] >= 7


def test_forecast_errors(client):
    assert client.post("/forecast", json={"sku_id": "SKU-99", "store_id": 1}).status_code == 404
    assert client.post("/forecast", json={"sku_id": "SKU-01", "store_id": 1, "horizon_days": 500}).status_code == 422


def test_reorder_plan_endpoint(client):
    r = client.post("/reorder-plan", json={"store_id": 3, "service_level": 0.95})
    assert r.status_code == 200
    body = r.json()
    assert len(body["lines"]) == 30
    assert body["n_orders"] == sum(line["order_now"] for line in body["lines"])
    assert client.post("/reorder-plan", json={"sku_ids": ["NOPE"]}).status_code == 404


def test_stockout_risk_endpoint(client):
    r = client.post("/stockout-risk", json={"store_id": 3, "horizon_days": 14, "min_probability": 0.5})
    assert r.status_code == 200
    assert all(i["stockout_probability"] >= 0.5 for i in r.json()["items"])


def test_ask_endpoint(client):
    r = client.post("/ask", json={"question": "What if we run a 20% promo on SKU-07 in store 2?"})
    assert r.status_code == 200
    body = r.json()
    assert body["intent"] == "what_if" and body["plan"]["discount_pct"] == 20
    assert body["result"]["uplift_units"] > 0 and body["grounded"]

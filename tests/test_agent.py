import json
from pathlib import Path

import pytest

from scopilot.agent.graph import ungrounded_numbers
from scopilot.agent.router import extract_horizon, keyword_route

CASES = [json.loads(line) for line in (Path(__file__).parents[1] / "data" / "agent_eval.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["question"][:40])
def test_keyword_router(case, ds):
    names = ds.skus.set_index("sku_id")["name"].to_dict()
    stores = ds.stores.set_index("store_id")["name"].to_dict()
    plan = keyword_route(case["question"], names, stores)
    assert (plan.intent, plan.sku_id, plan.store_id) == (case["intent"], case.get("sku_id"), case.get("store_id"))


def test_horizon_parsing():
    assert extract_horizon("next 2 weeks") == 14
    assert extract_horizon("over the next 10 days") == 10
    assert extract_horizon("next month") == 28


def test_grounding_check_flags_invented_numbers():
    result = {"total_p50": 365.62, "prob": 0.12, "date": "2026-01-01"}
    assert ungrounded_numbers("P50 is 365.6 units, risk 12% from 2026-01-01", result) == []
    assert ungrounded_numbers("P50 is 9999 units", result) == ["9999"]


def test_agent_end_to_end_stockout(copilot):
    out = copilot.agent.ask("Which SKUs will stock out in the next 2 weeks in store 3?")
    assert out["intent"] == "stockout_risk"
    assert out["plan"]["store_id"] == 3 and out["plan"]["horizon_days"] == 14
    assert out["grounded"] is True
    assert [s["node"] for s in out["trace"]] == ["plan", "stockout_risk", "answer"]
    top = out["result"]["at_risk"][0]["sku_id"]
    assert top in out["answer"]


def test_agent_explains_forecast_jump(copilot):
    out = copilot.agent.ask("Why did the forecast for SKU-12 jump?")
    assert out["intent"] == "explain"
    assert "promotions & price" in out["answer"]
    assert str(out["result"]["forecast_total"]) in out["answer"]


def test_agent_asks_for_missing_sku(copilot):
    out = copilot.agent.ask("give me a forecast please")
    assert "name a SKU" in out["answer"]

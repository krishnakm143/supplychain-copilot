import math

import numpy as np
import pandas as pd
import pytest

from scopilot.explain import explain_forecast_change
from scopilot.inventory import compute_policy, reorder_plan, simulate, stockout_risk
from scopilot.scenario import whatif_promo

SKU = pd.Series({"lead_time_days": 4, "lead_time_std": 0.0, "unit_cost": 5.0, "holding_rate": 0.25,
                 "order_cost": 50.0, "base_price": 8.0})


def test_policy_formulas():
    p = compute_policy("SKU-X", 1, mu_d=10, sigma_d=3, sku_row=SKU, service_level=0.95)
    assert p.safety_stock == pytest.approx(1.6449 * 3 * 2, rel=1e-3)
    assert p.reorder_point == pytest.approx(40 + p.safety_stock)
    assert p.eoq == pytest.approx(math.sqrt(2 * 3650 * 50 / 1.25))
    hi = compute_policy("SKU-X", 1, 10, 3, SKU, 0.99)
    assert hi.safety_stock > p.safety_stock


def test_simulation_accounting():
    demand = np.full(30, 10)
    res = simulate(demand, rop=np.full(30, 50.0), qty=np.full(30, 100.0), on_hand0=100,
                   lead_times=np.full(30, 3), sku_row=SKU)
    assert res["served"] + res["lost_units"] == res["demand"] == 300
    assert res["lost_units"] == 0  # ROP covers lead-time demand
    starved = simulate(demand, np.full(30, -1.0), np.full(30, 1.0), 20, np.full(30, 3), SKU)
    assert starved["lost_units"] == 280 and starved["stockout_days"] == 28


def test_stockout_risk_ranked(engine):
    df = stockout_risk(engine, store_id=3, horizon=14)
    assert len(df) == 30 and (df["store_id"] == 3).all()
    assert df["stockout_probability"].is_monotonic_decreasing
    assert df["stockout_probability"].between(0, 1).all()


def test_reorder_plan_orders_only_below_rop(engine):
    df = reorder_plan(engine, store_id=1)
    ordered = df[df["order_now"]]
    assert (ordered["inventory_position"] <= ordered["reorder_point"]).all()
    assert (df.loc[~df["order_now"], "order_qty"] == 0).all()


def test_shapley_explanation_is_additive_and_finds_promo(engine):
    r = explain_forecast_change(engine, "SKU-12")
    assert sum(r["contributions"].values()) == pytest.approx(r["change_units"], abs=0.5)
    assert r["top_driver"] == "promo_price" and r["change_units"] > 0


def test_whatif_promo_lifts_demand(engine):
    r = whatif_promo(engine, "SKU-07", 2, discount=0.25, days=7)
    assert r["uplift_units"] > 0
    ps = r["per_store"][0]
    assert ps["scenario_stockout_prob"] >= ps["baseline_stockout_prob"]

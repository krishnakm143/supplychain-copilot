"""Agent tools. Each takes the fitted ForecastEngine and a Plan and returns a JSON-able dict
that contains every number the final answer is allowed to cite."""
from __future__ import annotations

import pandas as pd

from ..explain import explain_forecast_change
from ..forecast import ForecastEngine
from ..inventory import reorder_plan, stockout_risk
from ..scenario import whatif_promo
from .schemas import Plan


def _need_sku(plan: Plan) -> dict | None:
    if plan.sku_id is None:
        return {"error": "missing_sku", "message": "Please name a SKU (e.g. SKU-12) for this question."}
    return None


def tool_stockout_risk(engine: ForecastEngine, plan: Plan) -> dict:
    df = stockout_risk(engine, plan.store_id, plan.horizon_days, [plan.sku_id] if plan.sku_id else None)
    at_risk = df[df["stockout_probability"] >= 0.5]
    return {
        "store_id": plan.store_id,
        "horizon_days": plan.horizon_days,
        "as_of": str(engine.ds.last_date.date()),
        "n_series": int(len(df)),
        "n_at_risk": int(len(at_risk)),
        "at_risk": at_risk.head(10).to_dict(orient="records"),
        "assumption": "no new purchase orders beyond those already open",
    }


def tool_forecast(engine: ForecastEngine, plan: Plan) -> dict:
    if err := _need_sku(plan):
        return err
    stores = [plan.store_id] if plan.store_id else engine.ds.store_ids
    fcs = engine.forecast_batch([(plan.sku_id, s) for s in stores], plan.horizon_days)
    per_store = [fc.summary() for fc in fcs]
    return {
        "sku_id": plan.sku_id,
        "store_id": plan.store_id,
        "horizon_days": fcs[0].dates.size,
        "start": per_store[0]["start"],
        "end": per_store[0]["end"],
        "total_p10": round(sum(p["total_p10"] for p in per_store), 1),
        "total_p50": round(sum(p["total_p50"] for p in per_store), 1),
        "total_p90": round(sum(p["total_p90"] for p in per_store), 1),
        "per_store": per_store,
    }


def tool_explain(engine: ForecastEngine, plan: Plan) -> dict:
    if err := _need_sku(plan):
        return err
    return explain_forecast_change(engine, plan.sku_id, plan.store_id, min(plan.horizon_days, 14))


def tool_what_if(engine: ForecastEngine, plan: Plan) -> dict:
    if err := _need_sku(plan):
        return err
    disc = (plan.discount_pct if plan.discount_pct is not None else 20.0) / 100
    return whatif_promo(
        engine, plan.sku_id, plan.store_id, disc, 0, max(1, plan.promo_days), max(plan.horizon_days, plan.promo_days)
    )


def tool_reorder(engine: ForecastEngine, plan: Plan) -> dict:
    df = reorder_plan(engine, plan.store_id, [plan.sku_id] if plan.sku_id else None)
    orders = df[df["order_now"]]
    return {
        "store_id": plan.store_id,
        "service_level": 0.95,
        "n_series": int(len(df)),
        "n_orders": int(len(orders)),
        "total_order_value": round(float(orders["order_value"].sum()), 2),
        "orders": orders.head(10)[
            ["sku_id", "store_id", "inventory_position", "reorder_point", "safety_stock", "eoq", "order_qty", "order_value"]
        ].to_dict(orient="records"),
        "policies": df.head(3 if plan.sku_id is None else 4).to_dict(orient="records"),
    }


def tool_query_data(engine: ForecastEngine, plan: Plan) -> dict:
    ds = engine.ds
    end = ds.last_date
    start = end - pd.Timedelta(days=plan.lookback_days - 1)
    s = ds.sales[(ds.sales["date"] >= start)]
    if plan.store_id:
        s = s[s["store_id"] == plan.store_id]
    names = ds.skus.set_index("sku_id")["name"]
    window = {"from": str(start.date()), "to": str(end.date()), "store_id": plan.store_id}
    kind = plan.query or ("sku_history" if plan.sku_id else "top_skus")
    if kind == "sku_history" and plan.sku_id:
        cur = s[s["sku_id"] == plan.sku_id]
        prev_start = start - pd.Timedelta(days=plan.lookback_days)
        prev = ds.sales[(ds.sales["date"] >= prev_start) & (ds.sales["date"] < start) & (ds.sales["sku_id"] == plan.sku_id)]
        if plan.store_id:
            prev = prev[prev["store_id"] == plan.store_id]
        tot, ptot = float(cur["sales"].sum()), float(prev["sales"].sum())
        return {
            "query": kind, **window, "sku_id": plan.sku_id, "name": names[plan.sku_id],
            "units_sold": tot, "avg_daily_units": round(tot / plan.lookback_days, 1),
            "revenue": round(float((cur["sales"] * cur["price"]).sum()), 2),
            "stockout_days": int(cur["stockout"].sum()), "promo_days": int(cur["promo"].sum()),
            "previous_period_units": ptot,
            "change_pct": round(100 * (tot - ptot) / ptot, 1) if ptot else None,
        }
    if kind == "stockout_history":
        g = s.groupby("sku_id").agg(stockout_days=("stockout", "sum"), units_sold=("sales", "sum"))
        g = g.sort_values("stockout_days", ascending=False).head(5).reset_index()
        g["name"] = g["sku_id"].map(names)
        return {"query": kind, **window, "total_stockout_days": int(s["stockout"].sum()),
                "top": g.to_dict(orient="records")}
    s = s.assign(revenue=s["sales"] * s["price"])
    g = s.groupby("sku_id").agg(units_sold=("sales", "sum"), revenue=("revenue", "sum"))
    g = g.sort_values("units_sold", ascending=False).head(5).reset_index()
    g["revenue"] = g["revenue"].round(2)
    g["name"] = g["sku_id"].map(names)
    return {"query": "top_skus", **window, "top": g.to_dict(orient="records")}


TOOLS = {
    "stockout_risk": tool_stockout_risk,
    "forecast": tool_forecast,
    "explain": tool_explain,
    "what_if": tool_what_if,
    "reorder": tool_reorder,
    "query_data": tool_query_data,
}

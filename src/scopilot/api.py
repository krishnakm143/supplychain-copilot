"""FastAPI service: /health, /forecast, /reorder-plan, /stockout-risk, /ask."""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .forecast import PromoOverride
from .inventory import reorder_plan, stockout_risk
from .service import get_copilot


class PromoIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    discount_pct: float = Field(..., gt=0, le=70)
    start_offset: int = Field(0, ge=0, le=55)
    days: int = Field(7, ge=1, le=28)


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku_id: str = Field(..., examples=["SKU-12"])
    store_id: int = Field(..., ge=1, examples=[1])
    horizon_days: int = Field(14, ge=1, le=56)
    model: Literal["auto", "seasonal_naive", "ets", "gbm"] = "auto"
    promo: PromoIn | None = None


class ReorderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    store_id: int | None = Field(None, ge=1)
    sku_ids: list[str] | None = None
    service_level: float = Field(0.95, ge=0.5, le=0.999)
    only_orders: bool = False


class RiskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    store_id: int | None = Field(None, ge=1)
    horizon_days: int = Field(14, ge=1, le=56)
    min_probability: float = Field(0.5, ge=0, le=1)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(..., min_length=3, max_length=500)


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_copilot()  # load data + fit models once at startup
    yield


app = FastAPI(
    title="Supply Chain Copilot",
    version=__version__,
    description="Demand forecasting, inventory optimisation and a grounded NL analyst agent.",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    cp = get_copilot()
    return {
        "status": "ok",
        "version": __version__,
        "llm_mode": cp.agent.llm.mode,
        "series": int(cp.ds.inventory.shape[0]),
        "history_end": str(cp.ds.last_date.date()),
        "gbm_train_rows": cp.engine.gbm.n_train_ if cp.engine.gbm else 0,
        "model_selection_loaded": bool(cp.engine.selection),
    }


@app.post("/forecast")
def forecast(req: ForecastRequest) -> dict:
    cp = get_copilot()
    promo = None
    if req.promo:
        promo = PromoOverride(req.promo.discount_pct / 100, req.promo.start_offset, req.promo.days)
    try:
        fc = cp.engine.forecast(req.sku_id, req.store_id, req.horizon_days, req.model, promo)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'")) from exc
    return {**fc.summary(), "points": fc.to_records()}


@app.post("/reorder-plan")
def reorder(req: ReorderRequest) -> dict:
    cp = get_copilot()
    unknown = sorted(set(req.sku_ids or []) - set(cp.ds.sku_ids))
    if unknown or (req.store_id is not None and req.store_id not in cp.ds.store_ids):
        raise HTTPException(status_code=404, detail=f"unknown sku/store: {unknown or req.store_id}")
    df = reorder_plan(cp.engine, req.store_id, req.sku_ids, req.service_level)
    if req.only_orders:
        df = df[df["order_now"]]
    return {
        "as_of": str(cp.ds.last_date.date()),
        "service_level": req.service_level,
        "n_orders": int(df["order_now"].sum()),
        "total_order_value": round(float(df.loc[df["order_now"], "order_value"].sum()), 2),
        "lines": df.to_dict(orient="records"),
    }


@app.post("/stockout-risk")
def risk(req: RiskRequest) -> dict:
    cp = get_copilot()
    if req.store_id is not None and req.store_id not in cp.ds.store_ids:
        raise HTTPException(status_code=404, detail=f"unknown store {req.store_id}")
    df = stockout_risk(cp.engine, req.store_id, req.horizon_days)
    df = df[df["stockout_probability"] >= req.min_probability]
    return {"as_of": str(cp.ds.last_date.date()), "horizon_days": req.horizon_days,
            "items": df.astype(object).where(df.notna(), None).to_dict(orient="records")}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    t0 = time.perf_counter()
    out = get_copilot().agent.ask(req.question)
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return out

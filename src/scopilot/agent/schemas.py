from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Intent = Literal["stockout_risk", "forecast", "explain", "what_if", "reorder", "query_data"]
QueryKind = Literal["top_skus", "sku_history", "stockout_history"]
INTENTS: tuple[str, ...] = Intent.__args__  # type: ignore[attr-defined]


class Plan(BaseModel):
    """Structured routing decision produced by the LLM planner or the keyword router."""

    model_config = ConfigDict(extra="forbid")

    intent: Intent
    sku_id: str | None = Field(None, description="e.g. 'SKU-07'; null if the question names no product")
    store_id: int | None = Field(None, description="1-4; null means all stores")
    horizon_days: int = Field(14, description="forecast horizon in days (1-56)")
    discount_pct: float | None = Field(None, description="what-if promo discount in percent, e.g. 20")
    promo_days: int = Field(7, description="what-if promo length in days")
    query: QueryKind | None = Field(None, description="only for intent=query_data")
    lookback_days: int = Field(30, description="history window for query_data")
    rationale: str = Field("", description="one short sentence on why this routing")


class DraftAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(description="2-6 sentence answer for a supply-chain manager; only numbers from TOOL_RESULT")

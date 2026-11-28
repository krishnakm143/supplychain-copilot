"""LangGraph analyst agent.

    question -> [plan] --(intent)--> [stockout_risk | forecast | explain | what_if | reorder | query_data]
             -> [answer] -> END

* plan:   LLM planner (structured `Plan`), keyword router as the deterministic fallback;
          entities the LLM missed are back-filled from regex extraction and validated
          against the catalogue (unknown SKU/store -> None, horizon clamped).
* tools:  pure-python functions over the fitted ForecastEngine; they return JSON with every
          number the answer may use.
* answer: LLM writes prose from TOOL_RESULT only; a grounding check rejects any number not
          present in the tool output (or the question) and falls back to a template answer.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph

from ..forecast import ForecastEngine
from ..llm import LLMClient
from .router import keyword_route
from .schemas import INTENTS, DraftAnswer, Plan
from .tools import TOOLS

PLANNER_SYSTEM = """You route questions from retail supply-chain managers to exactly one analysis tool.
Tools (intent):
- stockout_risk: which SKUs will run out of stock in the next N days (optionally per store)
- forecast: future demand for a SKU (optionally per store, horizon in days)
- explain: why a SKU's forecast changed / what drives it
- what_if: effect of a hypothetical promotion/discount on a SKU
- reorder: purchase-order recommendations, safety stock, reorder points, EOQ
- query_data: historical facts (top sellers, a SKU's past sales, past stockouts)
Return null for entities the question does not mention. Weeks = 7 days."""

ANSWER_SYSTEM = """You are a supply-chain analyst. Answer the manager's question in 2-6 sentences using ONLY
numbers that appear verbatim in TOOL_RESULT (you may round to fewer decimals but never invent numbers).
Name SKUs and stores explicitly. Mention key assumptions. No markdown headings."""


class AgentState(TypedDict, total=False):
    question: str
    plan: dict
    result: dict
    answer: str
    answer_source: str
    grounded: bool
    trace: list[dict]


# ---- grounding -----------------------------------------------------------------------------
_NUM = re.compile(r"(?<![A-Za-z\d.])\d+(?:,\d{3})*(?:\.\d+)?")  # unsigned; signs compared via abs()


def _numbers_in(obj: Any, out: set[float]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        out.add(float(obj))
    elif isinstance(obj, str):
        for m in _NUM.findall(obj):
            out.add(float(m.replace(",", "")))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _numbers_in(k, out)
            _numbers_in(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _numbers_in(v, out)


def ungrounded_numbers(answer: str, result: dict, question: str = "") -> list[str]:
    """Numbers in `answer` that cannot be traced to the tool result (allowing rounding / % scaling)."""
    allowed: set[float] = set()
    _numbers_in(result, allowed)
    _numbers_in(question, allowed)
    allowed |= {float(x) for x in range(0, 11)} | {50.0, 80.0, 90.0, 95.0, 100.0}  # small counts, policy constants
    variants = np.array(sorted({abs(x) for a in allowed for x in (a, a * 100)}))
    bad = []
    for tok in _NUM.findall(re.sub(r"SKU-\d+", "", answer)):
        v = float(tok.replace(",", ""))
        # a cited number may be the source value rounded to 0-2 decimals, nothing looser
        tol = 0.5 if "." not in tok else 0.5 * 10 ** -len(tok.split(".")[1])
        if not np.any(np.abs(variants - v) <= tol + 1e-9):
            bad.append(tok)
    return bad


# ---- templates (offline answers; also the fallback when the LLM is not grounded) -----------
def _scope(store: int | None) -> str:
    return f"store {store}" if store else "all stores"


def template_answer(plan: Plan, r: dict) -> str:
    if "error" in r:
        return r["message"]
    i = plan.intent
    if i == "stockout_risk":
        if not r["at_risk"]:
            return (f"No SKU in {_scope(r['store_id'])} has a >=50% chance of stocking out in the next "
                    f"{r['horizon_days']} days (as of {r['as_of']}, counting open orders).")
        lines = []
        for x in r["at_risk"][:5]:
            when = f"projected to run out on {x['projected_stockout_date']}" if x["projected_stockout_date"] else "tight"
            lines.append(
                f"{x['sku_id']} (store {x['store_id']}): {x['on_hand']} on hand vs P50 demand {x['forecast_p50']}, "
                f"stockout probability {x['stockout_probability']:.0%}, {when}"
                + (f", order by {x['order_by_date']}" if x.get("order_by_date") else "")
            )
        return (f"{r['n_at_risk']} of {r['n_series']} SKU-store combinations in {_scope(r['store_id'])} are likely "
                f"(>=50%) to stock out in the next {r['horizon_days']} days, assuming {r['assumption']}. Most urgent: "
                + "; ".join(lines) + ".")
    if i == "forecast":
        models = sorted({p["model"] for p in r["per_store"]})
        return (f"Forecast for {r['sku_id']} in {_scope(r['store_id'])}, {r['start']} to {r['end']} "
                f"({r['horizon_days']} days): P50 {r['total_p50']} units, 80% interval "
                f"{r['total_p10']}-{r['total_p90']} units (model: {', '.join(models)}).")
    if i == "explain":
        c = r["contributions"]
        parts = ", ".join(f"{r['contribution_labels'][g]} {v:+.1f}" for g, v in c.items())
        extra = ""
        if r["forecast_promo_days"] and r["top_driver"] == "promo_price":
            extra = (f" The forecast window contains {r['forecast_promo_days']} promo store-days at an average "
                     f"{r['forecast_avg_discount_pct']}% discount versus {r['reference_promo_days']} in the reference window.")
        chg = f"{r['change_pct']:+.1f}%" if r["change_pct"] is not None else "n/a"
        return (f"For {r['sku_id']} ({_scope(r['store_id'])}) the model expects {r['forecast_total']} units in "
                f"{r['forecast_window']} vs {r['reference_model_total']} for {r['reference_window']} "
                f"(actual sales {r['reference_actual_sales']}), a change of {r['change_units']:+.1f} units ({chg}). "
                f"Shapley attribution by feature group: {parts}. Main driver: {r['contribution_labels'][r['top_driver']]}."
                + extra)
    if i == "what_if":
        risk = "; ".join(
            f"store {p['store_id']} stockout risk {p['baseline_stockout_prob']:.0%} -> {p['scenario_stockout_prob']:.0%}"
            for p in r["per_store"]
        )
        return (f"A {r['discount_pct']}% promo on {r['sku_id']} ({_scope(r['store_id'])}) during {r['promo_window']} "
                f"lifts expected units over {r['horizon_days']} days from {r['baseline_units']} to {r['scenario_units']} "
                f"({r['uplift_pct']:+.1f}%), revenue {r['baseline_revenue']} -> {r['scenario_revenue']}, margin change "
                f"{r['margin_change']:+.2f}. Inventory impact: {risk}.")
    if i == "reorder":
        if not r["orders"]:
            return f"No purchase orders are needed now in {_scope(r['store_id'])}: every inventory position is above its reorder point."
        top = "; ".join(
            f"{o['sku_id']} @ store {o['store_id']}: order {o['order_qty']} (position {o['inventory_position']} <= ROP "
            f"{o['reorder_point']}, safety stock {o['safety_stock']}, EOQ {o['eoq']})" for o in r["orders"][:5]
        )
        return (f"{r['n_orders']} of {r['n_series']} series in {_scope(r['store_id'])} should be reordered now at a "
                f"{r['service_level']:.0%} service level, total value {r['total_order_value']}. Largest: {top}.")
    # query_data
    if r["query"] == "sku_history":
        chg = f" ({r['change_pct']:+.1f}% vs the previous period's {r['previous_period_units']:.0f})" if r["change_pct"] is not None else ""
        return (f"{r['sku_id']} ({r['name']}) sold {r['units_sold']:.0f} units in {_scope(r['store_id'])} from {r['from']} "
                f"to {r['to']}{chg}, {r['avg_daily_units']} per day, revenue {r['revenue']}, with {r['stockout_days']} "
                f"stockout days and {r['promo_days']} promo days.")
    if r["query"] == "stockout_history":
        top = ", ".join(f"{x['sku_id']} ({x['name']}) {x['stockout_days']} days" for x in r["top"])
        return (f"{_scope(r['store_id']).capitalize()} recorded {r['total_stockout_days']} SKU-store stockout days "
                f"from {r['from']} to {r['to']}. Most affected: {top}.")
    top = ", ".join(f"{x['sku_id']} ({x['name']}) {x['units_sold']:.0f} units / {x['revenue']}" for x in r["top"])
    return f"Top sellers in {_scope(r['store_id'])} from {r['from']} to {r['to']}: {top}."


# ---- agent ---------------------------------------------------------------------------------
class AnalystAgent:
    def __init__(self, engine: ForecastEngine, llm: LLMClient | None = None):
        self.engine = engine
        self.llm = llm or LLMClient()
        ds = engine.ds
        self.sku_names = ds.skus.set_index("sku_id")["name"].to_dict()
        self.store_names = ds.stores.set_index("store_id")["name"].to_dict()
        self.graph = self._build()

    # nodes
    def _plan(self, state: AgentState) -> AgentState:
        q = state["question"]
        t0 = time.perf_counter()
        fallback = keyword_route(q, self.sku_names, self.store_names)
        catalogue = ", ".join(f"{k}={v}" for k, v in self.sku_names.items())
        stores = ", ".join(f"{k}={v}" for k, v in self.store_names.items())
        plan = self.llm.structured(
            PLANNER_SYSTEM,
            f"SKUs: {catalogue}\nStores: {stores}\nData ends {self.engine.ds.last_date.date()}.\n\nQuestion: {q}",
            Plan,
            fallback=lambda: fallback,
            effort="low",
        )
        plan = self._validate(plan, fallback)
        step = {"node": "plan", "source": "keyword" if plan.rationale == "keyword router" else self.llm.mode,
                "plan": plan.model_dump(), "ms": round((time.perf_counter() - t0) * 1000, 1)}
        return {"plan": plan.model_dump(), "trace": [*state.get("trace", []), step]}

    def _validate(self, plan: Plan, fallback: Plan) -> Plan:
        data = plan.model_dump()
        for key in ("sku_id", "store_id", "discount_pct", "query"):
            if data.get(key) is None and getattr(fallback, key) is not None:
                data[key] = getattr(fallback, key)
        if data["sku_id"] not in self.sku_names:
            data["sku_id"] = fallback.sku_id if fallback.sku_id in self.sku_names else None
        if data["store_id"] not in self.store_names:
            data["store_id"] = None
        data["horizon_days"] = int(min(max(data["horizon_days"] or 14, 1), self.engine.settings.max_horizon))
        data["lookback_days"] = int(min(max(data["lookback_days"] or 30, 1), 365))
        data["promo_days"] = int(min(max(data["promo_days"] or 7, 1), 28))
        if data["intent"] not in INTENTS:
            data["intent"] = fallback.intent
        return Plan(**data)

    def _tool_node(self, name: str):
        def run(state: AgentState) -> AgentState:
            t0 = time.perf_counter()
            plan = Plan(**state["plan"])
            result = json.loads(json.dumps(TOOLS[name](self.engine, plan), default=str))
            step = {"node": name, "ms": round((time.perf_counter() - t0) * 1000, 1)}
            return {"result": result, "trace": [*state.get("trace", []), step]}

        return run

    def _answer(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        plan, result = Plan(**state["plan"]), state["result"]
        template = template_answer(plan, result)
        draft = self.llm.structured(
            ANSWER_SYSTEM,
            f"QUESTION: {state['question']}\n\nTOOL_RESULT:\n{json.dumps(result)[:12000]}",
            DraftAnswer,
            fallback=lambda: DraftAnswer(answer=template),
        )
        answer, source = draft.answer, ("template" if draft.answer == template else "llm")
        bad = ungrounded_numbers(answer, result, state["question"]) if source == "llm" else []
        if bad:
            answer, source = template, "template (llm answer rejected: ungrounded numbers)"
        step = {"node": "answer", "source": source, "ungrounded": bad, "ms": round((time.perf_counter() - t0) * 1000, 1)}
        return {"answer": answer, "answer_source": source, "grounded": not ungrounded_numbers(answer, result, state["question"]),
                "trace": [*state.get("trace", []), step]}

    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("plan", self._plan)
        for name in TOOLS:
            g.add_node(name, self._tool_node(name))
            g.add_edge(name, "answer")
        g.add_node("answer", self._answer)
        g.add_edge(START, "plan")
        g.add_conditional_edges("plan", lambda s: s["plan"]["intent"], {n: n for n in TOOLS})
        g.add_edge("answer", END)
        return g.compile()

    def ask(self, question: str) -> dict:
        out = self.graph.invoke({"question": question, "trace": []})
        return {
            "question": question,
            "answer": out["answer"],
            "intent": out["plan"]["intent"],
            "plan": out["plan"],
            "result": out["result"],
            "answer_source": out["answer_source"],
            "grounded": out["grounded"],
            "llm_mode": self.llm.mode,
            "trace": out["trace"],
        }

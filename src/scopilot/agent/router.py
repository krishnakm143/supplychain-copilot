"""Deterministic keyword router + entity extraction. Used as the LLM planner's fallback and
to back-fill entities the LLM missed."""
from __future__ import annotations

import re

from .schemas import Plan

_WORD_NUM = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "eight": 8}

_INTENT_PATTERNS: list[tuple[str, str]] = [
    ("what_if", r"what[\s-]if|\bscenario\b|\bsimulat|\bif we (run|ran|put|do|offer|give)\b|\bimpact of (a|an)\b.*\b(promo|discount)"),
    ("explain", r"\bwhy\b|\bdrivers?\b|\bexplain|\bjump|\bspike|\bdrop(ped)?\b|\bwhat changed\b|\bdriving\b"),
    ("stockout_risk", r"stock[\s-]?out|run(ning)? out|out of stock|\bshortage|\bat risk\b"),
    ("reorder", r"re-?order|\border\b|replenish|safety stock|\beoq\b|\bpurchase|\breorder point"),
    ("forecast", r"forecast|predict|\bexpect|projection|how many .* (sell|need)|\bdemand\b|\bwill .* sell"),
    ("query_data", r"\btop\b|\bbest\b|\bworst\b|\bsold\b|\bsales\b|\bhistory\b|\blast\b|\bpast\b|\btrend"),
]
_PAST = r"\b(last|past|previous|history|historical|happened|did)\b"


def extract_sku(text: str, sku_names: dict[str, str] | None = None) -> str | None:
    m = re.search(r"\bsku[\s_#-]?0*(\d{1,3})\b", text, re.I)
    if m:
        return f"SKU-{int(m.group(1)):02d}"
    if sku_names:
        low = text.lower()
        for sku, name in sku_names.items():
            if name.lower() in low:
                return sku
    return None


def extract_store(text: str, store_names: dict[int, str] | None = None) -> int | None:
    m = re.search(r"\bstore\s*(?:#|no\.?|number)?\s*(\d+)\b", text, re.I)
    if m:
        return int(m.group(1))
    if store_names:
        low = text.lower()
        for sid, name in store_names.items():
            if name.lower() in low:
                return sid
    return None


def extract_horizon(text: str, default: int = 14) -> int:
    low = text.lower()
    m = re.search(r"(\d+|a|one|two|three|four|five|six|eight)\s*(day|week|month)s?", low)
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else _WORD_NUM[m.group(1)]
        return n * {"day": 1, "week": 7, "month": 28}[m.group(2)]
    if "tomorrow" in low:
        return 1
    if "next week" in low or "this week" in low:
        return 7
    if "next month" in low:
        return 28
    return default


def extract_discount(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(%|percent|pct)", text, re.I)
    return float(m.group(1)) if m else None


def keyword_intent(text: str) -> str:
    low = text.lower()
    for intent, pat in _INTENT_PATTERNS:
        if re.search(pat, low):
            if intent == "stockout_risk" and re.search(_PAST, low):
                return "query_data"
            return intent
    if extract_discount(low) is not None and re.search(r"promo|discount|sale\b", low):
        return "what_if"
    return "query_data"


def keyword_route(
    question: str, sku_names: dict[str, str] | None = None, store_names: dict[int, str] | None = None
) -> Plan:
    intent = keyword_intent(question)
    low = question.lower()
    sku = extract_sku(question, sku_names)
    store = extract_store(question, store_names)
    query = None
    if intent == "query_data":
        if re.search(r"stock[\s-]?out|out of stock", low):
            query = "stockout_history"
        elif sku and not re.search(r"\btop\b|\bbest\b|\bworst\b", low):
            query = "sku_history"
        else:
            query = "top_skus"
    if intent == "what_if" and extract_discount(question) is None and re.search(r"what[\s-]if|promo", low) is None:
        intent = "forecast"
    promo_days = 7
    m = re.search(r"for\s+(\d+|a|one|two)\s*(day|week)s?", low)
    if intent == "what_if" and m:
        n = int(m.group(1)) if m.group(1).isdigit() else _WORD_NUM[m.group(1)]
        promo_days = n * (7 if m.group(2) == "week" else 1)
    return Plan(
        intent=intent,  # type: ignore[arg-type]
        sku_id=sku,
        store_id=store,
        horizon_days=14 if intent == "query_data" else extract_horizon(question, 14),
        discount_pct=extract_discount(question),
        promo_days=promo_days,
        query=query,  # type: ignore[arg-type]
        lookback_days=extract_horizon(question, 30) if intent == "query_data" else 30,
        rationale="keyword router",
    )

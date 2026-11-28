"""Explain forecast changes with exact Shapley values over *feature groups*.

Question answered: "why is the next-14-day forecast different from the last 14 days?"
For each day i we pair a reference row (the same series, i days into the trailing window)
with a target row (i days into the forecast window). Swapping feature groups
(history / calendar / holiday / promo_price) from reference to target and re-scoring the
GBM median model gives a cooperative game with only 4 players, so exact Shapley values
need just 2^4 = 16 batched predictions. Contributions are additive: they sum exactly to
forecast_total - reference_total (both as scored by the model).
"""
from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

from .calendar import holiday_frame
from .features import EXPLAINABLE_GROUPS, FEATURE_GROUPS, build_features
from .forecast import ForecastEngine

GROUP_LABELS = {
    "history": "recent sales level (lags / rolling means)",
    "calendar": "calendar & seasonality (weekday, month, day-of-year)",
    "holiday": "holidays",
    "promo_price": "promotions & price",
}


def _subsets(n: int):
    for k in range(n + 1):
        yield from combinations(range(n), k)


def shapley_groups(engine: ForecastEngine, ref: pd.DataFrame, tgt: pd.DataFrame) -> tuple[dict, float, float]:
    groups = EXPLAINABLE_GROUPS
    n = len(groups)
    subsets = list(_subsets(n))
    frames = []
    for s in subsets:
        x = ref.copy()
        for gi in s:
            cols = FEATURE_GROUPS[groups[gi]]
            x[cols] = tgt[cols].to_numpy()
        frames.append(x)
    preds = engine.gbm.predict_median(pd.concat(frames, ignore_index=True)).reshape(len(subsets), len(ref))
    value = {s: float(p.sum()) for s, p in zip(subsets, preds)}
    phi = {}
    for gi, g in enumerate(groups):
        total = 0.0
        for s in subsets:
            if gi in s:
                continue
            w = factorial(len(s)) * factorial(n - len(s) - 1) / factorial(n)
            with_g = tuple(sorted(s + (gi,)))
            total += w * (value[with_g] - value[s])
        phi[g] = total
    return phi, value[()], value[tuple(range(n))]


def explain_forecast_change(
    engine: ForecastEngine, sku: str, store: int | None = None, horizon: int = 14
) -> dict:
    horizon = int(np.clip(horizon, 1, 14))
    stores = [store] if store is not None else engine.ds.store_ids
    dates = engine.future_dates(horizon)
    contrib = dict.fromkeys(EXPLAINABLE_GROUPS, 0.0)
    ref_model = tgt_model = ref_actual = 0.0
    promo_days = ref_promo_days = 0
    discounts: list[float] = []
    for st in stores:
        disc = engine.future_discount(sku, st, dates, None)
        panel = engine.series_panel(sku, st, dates, disc)
        feats = build_features(panel, engine.sku_order)
        tgt = feats.tail(horizon).reset_index(drop=True)
        ref = feats.iloc[-2 * horizon : -horizon].reset_index(drop=True)
        phi, v0, v1 = shapley_groups(engine, ref, tgt)
        for g in contrib:
            contrib[g] += phi[g]
        ref_model += v0
        tgt_model += v1
        ref_actual += float(ref["sales"].sum())
        promo_days += int((tgt["promo"] > 0).sum())
        ref_promo_days += int((ref["promo"] > 0).sum())
        discounts += tgt.loc[tgt["promo"] > 0, "discount"].tolist()
    hol = holiday_frame(dates)
    holidays = sorted(set(hol.loc[hol["is_holiday"] == 1, "holiday"]))
    delta = tgt_model - ref_model
    ranked = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)
    return {
        "sku_id": sku,
        "store_id": store,
        "stores": stores,
        "horizon_days": horizon,
        "reference_window": f"{(dates[0] - pd.Timedelta(days=horizon)).date()}..{(dates[0] - pd.Timedelta(days=1)).date()}",
        "forecast_window": f"{dates[0].date()}..{dates[-1].date()}",
        "reference_actual_sales": round(ref_actual, 1),
        "reference_model_total": round(ref_model, 1),
        "forecast_total": round(tgt_model, 1),
        "change_units": round(delta, 1),
        "change_pct": round(100 * delta / ref_model, 1) if ref_model > 0 else None,
        "contributions": {g: round(v, 1) for g, v in ranked},
        "contribution_labels": {g: GROUP_LABELS[g] for g, _ in ranked},
        "top_driver": ranked[0][0],
        "forecast_promo_days": promo_days,
        "reference_promo_days": ref_promo_days,
        "forecast_avg_discount_pct": round(100 * float(np.mean(discounts)), 1) if discounts else 0.0,
        "holidays_in_forecast_window": holidays,
    }

"""What-if promotion scenarios: re-score the GBM with a hypothetical discount and compare."""
from __future__ import annotations

import numpy as np

from .forecast import ForecastEngine, PromoOverride
from .inventory import Z_SPREAD, normal_cdf


def whatif_promo(
    engine: ForecastEngine,
    sku: str,
    store: int | None = None,
    discount: float = 0.2,
    start_offset: int = 0,
    days: int = 7,
    horizon: int = 14,
) -> dict:
    discount = float(np.clip(discount, 0.0, 0.7))
    horizon = max(horizon, start_offset + days)
    stores = [store] if store is not None else engine.ds.store_ids
    pairs = [(sku, s) for s in stores]
    promo = PromoOverride(discount=discount, start_offset=start_offset, days=days)
    base = engine.forecast_batch(pairs, horizon, model="gbm")
    scen = engine.forecast_batch(pairs, horizon, model="gbm", promo=promo)
    skus = engine.ds.skus.set_index("sku_id")
    price, cost = float(skus.loc[sku, "base_price"]), float(skus.loc[sku, "unit_cost"])
    inv = engine.ds.inventory.set_index(["sku_id", "store_id"])
    per_store = []
    tot = dict(base_units=0.0, scen_units=0.0, base_rev=0.0, scen_rev=0.0, base_margin=0.0, scen_margin=0.0)
    for b, s in zip(base, scen):
        bp = price * (1 - b.discount)
        sp = price * (1 - s.discount)
        bu, su = float(b.q.p50.sum()), float(s.q.p50.sum())
        r = inv.loc[(sku, b.store_id)]
        avail = int(r.on_hand) + (int(r.on_order) if 0 <= r.order_eta_days < horizon else 0)

        def risk(fc):
            sig = np.sqrt(np.sum(((fc.q.p90 - fc.q.p10) / Z_SPREAD) ** 2))
            return 1 - normal_cdf((avail - fc.q.p50.sum()) / max(sig, 1e-6))

        per_store.append(
            {
                "store_id": b.store_id,
                "baseline_units": round(bu, 1),
                "scenario_units": round(su, 1),
                "uplift_pct": round(100 * (su - bu) / bu, 1) if bu > 0 else None,
                "available_stock": avail,
                "baseline_stockout_prob": round(float(risk(b)), 3),
                "scenario_stockout_prob": round(float(risk(s)), 3),
            }
        )
        tot["base_units"] += bu
        tot["scen_units"] += su
        tot["base_rev"] += float(np.sum(b.q.p50 * bp))
        tot["scen_rev"] += float(np.sum(s.q.p50 * sp))
        tot["base_margin"] += float(np.sum(b.q.p50 * (bp - cost)))
        tot["scen_margin"] += float(np.sum(s.q.p50 * (sp - cost)))
    bu, su = tot["base_units"], tot["scen_units"]
    return {
        "sku_id": sku,
        "store_id": store,
        "discount_pct": round(100 * discount, 1),
        "promo_window": f"{base[0].dates[start_offset].date()}..{base[0].dates[start_offset + days - 1].date()}",
        "horizon_days": horizon,
        "baseline_units": round(bu, 1),
        "scenario_units": round(su, 1),
        "uplift_units": round(su - bu, 1),
        "uplift_pct": round(100 * (su - bu) / bu, 1) if bu > 0 else None,
        "baseline_revenue": round(tot["base_rev"], 2),
        "scenario_revenue": round(tot["scen_rev"], 2),
        "margin_change": round(tot["scen_margin"] - tot["base_margin"], 2),
        "per_store": per_store,
    }

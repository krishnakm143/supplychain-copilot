"""Inventory policy from forecast quantiles: safety stock, reorder point, EOQ, stockout risk,
plus a lost-sales simulation comparing policies on realised (true) demand.

Daily demand uncertainty is read off the forecast quantiles: for a normal distribution
P90 - P10 = 2 * 1.2816 * sigma, so sigma_d ~= (P90 - P10) / 2.563. Lead-time demand
uncertainty combines demand and lead-time variability:

    sigma_LT = sqrt(L * sigma_d^2 + mu_d^2 * sigma_L^2)
    SS  = z(service level) * sigma_LT          ROP = mu_d * L + SS
    EOQ = sqrt(2 * D_annual * S / (h * c))
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd

from .data import Dataset
from .forecast import ForecastEngine, ForecastResult

Z_SPREAD = 2 * 1.2815515655446004


def z_value(service_level: float) -> float:
    return NormalDist().inv_cdf(min(max(service_level, 0.5), 0.9999))


def normal_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


@dataclass
class Policy:
    sku_id: str
    store_id: int
    mu_daily: float
    sigma_daily: float
    lead_time_days: float
    lead_time_std: float
    service_level: float
    safety_stock: float
    reorder_point: float
    eoq: float

    def as_dict(self) -> dict:
        return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def compute_policy(
    sku_id: str,
    store_id: int,
    mu_d: float,
    sigma_d: float,
    sku_row: pd.Series,
    service_level: float = 0.95,
) -> Policy:
    L, sL = float(sku_row["lead_time_days"]), float(sku_row["lead_time_std"])
    sigma_lt = math.sqrt(L * sigma_d**2 + (mu_d**2) * sL**2)
    ss = z_value(service_level) * sigma_lt
    h = float(sku_row["unit_cost"]) * float(sku_row["holding_rate"])
    annual = max(mu_d, 1e-6) * 365
    eoq = math.sqrt(2 * annual * float(sku_row["order_cost"]) / h) if h > 0 else annual / 12
    return Policy(sku_id, store_id, mu_d, sigma_d, L, sL, service_level, ss, mu_d * L + ss, max(eoq, 1.0))


def policy_from_forecast(fc: ForecastResult, sku_row: pd.Series, service_level: float = 0.95) -> Policy:
    mu_d = float(np.mean(fc.q.p50))
    sigma_d = float(np.mean((fc.q.p90 - fc.q.p10) / Z_SPREAD))
    return compute_policy(fc.sku_id, fc.store_id, mu_d, sigma_d, sku_row, service_level)


# ---- operational views ------------------------------------------------------------------
def _scope(ds: Dataset, store_id: int | None, sku_ids: list[str] | None) -> list[tuple[str, int]]:
    inv = ds.inventory
    if store_id is not None:
        inv = inv[inv.store_id == store_id]
    if sku_ids:
        inv = inv[inv.sku_id.isin(sku_ids)]
    return [(r.sku_id, int(r.store_id)) for r in inv.sort_values(["store_id", "sku_id"]).itertuples()]


def stockout_risk(
    engine: ForecastEngine,
    store_id: int | None = None,
    horizon: int = 14,
    sku_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Probability each series runs out within `horizon` days if no *new* order is placed.

    Available stock = on hand + open orders arriving inside the horizon (at their ETA).
    Cumulative demand ~ Normal(sum P50, sqrt(sum sigma_i^2)).
    """
    ds = engine.ds
    pairs = _scope(ds, store_id, sku_ids)
    fcs = engine.forecast_batch(pairs, horizon)
    inv = ds.inventory.set_index(["sku_id", "store_id"])
    lead_times = ds.skus.set_index("sku_id")["lead_time_days"]
    rows = []
    for fc in fcs:
        r = inv.loc[(fc.sku_id, fc.store_id)]
        eta = int(r.order_eta_days)
        arriving = int(r.on_order) if 0 <= eta < horizon else 0
        available = int(r.on_hand) + arriving
        cum = np.cumsum(fc.q.p50)
        sig = np.sqrt(np.cumsum(((fc.q.p90 - fc.q.p10) / Z_SPREAD) ** 2))
        stock_path = int(r.on_hand) + arriving * (np.arange(horizon) >= eta)
        short = np.flatnonzero(cum > stock_path)
        prob = 1 - normal_cdf((available - cum[-1]) / max(sig[-1], 1e-6))
        rows.append(
            {
                "sku_id": fc.sku_id,
                "store_id": fc.store_id,
                "on_hand": int(r.on_hand),
                "on_order": int(r.on_order),
                "order_eta_days": eta,
                "forecast_p50": round(float(cum[-1]), 1),
                "forecast_p90": round(float(fc.q.p90.sum()), 1),
                "days_of_cover": round(float(r.on_hand / max(np.mean(fc.q.p50), 1e-6)), 1),
                "stockout_probability": round(float(prob), 3),
                "projected_stockout_date": (
                    fc.dates[short[0]].strftime("%Y-%m-%d") if short.size else None
                ),
                "order_by_date": (
                    (fc.dates[short[0]] - pd.Timedelta(days=int(lead_times[fc.sku_id]))).strftime("%Y-%m-%d")
                    if short.size
                    else None
                ),
                "model": fc.model,
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values(["stockout_probability", "days_of_cover"], ascending=[False, True]).reset_index(
        drop=True
    )


def reorder_plan(
    engine: ForecastEngine,
    store_id: int | None = None,
    sku_ids: list[str] | None = None,
    service_level: float = 0.95,
    horizon: int = 28,
) -> pd.DataFrame:
    """Order recommendation per series: order up to ROP + EOQ when inventory position <= ROP."""
    ds = engine.ds
    pairs = _scope(ds, store_id, sku_ids)
    skus = ds.skus.set_index("sku_id")
    inv = ds.inventory.set_index(["sku_id", "store_id"])
    rows = []
    for fc in engine.forecast_batch(pairs, horizon):
        pol = policy_from_forecast(fc, skus.loc[fc.sku_id], service_level)
        r = inv.loc[(fc.sku_id, fc.store_id)]
        position = int(r.on_hand) + int(r.on_order)
        qty = math.ceil(pol.reorder_point + pol.eoq - position) if position <= pol.reorder_point else 0
        rows.append(
            {
                **pol.as_dict(),
                "on_hand": int(r.on_hand),
                "on_order": int(r.on_order),
                "inventory_position": position,
                "order_now": bool(qty > 0),
                "order_qty": int(qty),
                "order_value": round(qty * float(skus.loc[fc.sku_id, "unit_cost"]), 2),
                "model": fc.model,
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values(["order_now", "order_value"], ascending=[False, False]).reset_index(drop=True)


# ---- simulation -------------------------------------------------------------------------
def simulate(
    demand: np.ndarray,
    rop: np.ndarray,
    qty: np.ndarray,
    on_hand0: int,
    lead_times: np.ndarray,
    sku_row: pd.Series,
) -> dict:
    """Lost-sales continuous-review (s, Q) simulation; rop/qty may change daily (re-planning)."""
    on_hand, pipeline = int(on_hand0), []
    served = lost = holding_units = orders = 0.0
    stockout_days = 0
    for t, d in enumerate(demand):
        on_hand += sum(q for day, q in pipeline if day == t)
        pipeline = [(day, q) for day, q in pipeline if day != t]
        sold = min(on_hand, int(d))
        served += sold
        lost += d - sold
        stockout_days += int(sold < d)
        on_hand -= sold
        holding_units += on_hand
        position = on_hand + sum(q for _, q in pipeline)
        if position <= rop[t]:
            pipeline.append((t + int(lead_times[t]), int(math.ceil(qty[t]))))
            orders += 1
    n = len(demand)
    unit_cost = float(sku_row["unit_cost"])
    margin = float(sku_row["base_price"]) - unit_cost
    hold = holding_units * unit_cost * float(sku_row["holding_rate"]) / 365
    order_cost = orders * float(sku_row["order_cost"])
    lost_margin = lost * margin
    return {
        "demand": float(np.sum(demand)),
        "served": served,
        "lost_units": lost,
        "stockout_days": stockout_days,
        "days": n,
        "avg_on_hand": holding_units / n,
        "holding_cost": hold,
        "ordering_cost": order_cost,
        "lost_margin": lost_margin,
        "total_cost": hold + order_cost + lost_margin,
    }


def compare_policies(
    ds: Dataset,
    backtest_preds: pd.DataFrame,
    service_levels: tuple[float, ...] = (0.80, 0.90, 0.95, 0.98),
    seed: int = 11,
) -> pd.DataFrame:
    """Replay the backtest window with policies re-planned at every fold origin.

    * naive_no_ss      - ROP = trailing-28-day mean x lead time (no safety stock)
    * history_std@SL   - textbook: SS = z * std(trailing 90d sales) * sqrt(L)
    * forecast_q@SL    - SS/ROP from the GBM P10/P50/P90 forecast (this project)

    All policies see identical true demand and identical lead-time draws (common random
    numbers), so differences are attributable to the policy only.
    """
    rng = np.random.default_rng(seed)
    skus = ds.skus.set_index("sku_id")
    sales = ds.sales
    gbm = backtest_preds[backtest_preds["model"] == "gbm"]
    origins = sorted(gbm["origin"].unique())
    start, end = origins[0] + pd.Timedelta(days=1), gbm["date"].max()
    results = []
    for (store, sku), g in sales.groupby(["store_id", "sku_id"], sort=False):
        row = skus.loc[sku]
        row_fixed_lt = row.copy()
        row_fixed_lt["lead_time_std"] = 0.0  # history-based policies ignore lead-time variability
        win = g[(g["date"] >= start) & (g["date"] <= end)]
        demand = win["demand"].to_numpy()
        n = len(demand)
        lt = np.maximum(1, np.round(rng.normal(row.lead_time_days, row.lead_time_std, n))).astype(int)
        on_hand0 = int(g.loc[g["date"] < start, "on_hand"].iloc[-1])
        fold_of_day = np.searchsorted(np.array(origins, dtype="datetime64[ns]"), win["date"].to_numpy()) - 1
        gs = gbm[(gbm["store_id"] == store) & (gbm["sku_id"] == sku)]

        def plan(fn):
            rop, qty = np.zeros(n), np.zeros(n)
            for fi, origin in enumerate(origins):
                pol = fn(origin, fi)
                rop[fold_of_day == fi], qty[fold_of_day == fi] = pol.reorder_point, pol.eoq
            return rop, qty

        def hist_stats(origin):
            h = g[(g["date"] <= origin)]
            return h["sales"].tail(28).mean(), h["sales"].tail(90).std()

        policies = {}
        policies["naive_no_ss"] = plan(
            lambda o, fi: compute_policy(sku, store, hist_stats(o)[0], 0.0, row_fixed_lt, 0.5)
        )
        for sl in service_levels:
            policies[f"history_std@{sl:.2f}"] = plan(
                lambda o, fi, sl=sl: compute_policy(
                    sku, store, hist_stats(o)[0], hist_stats(o)[1], row_fixed_lt, sl
                )
            )

            def fq(o, fi, sl=sl):
                f = gs[gs["fold"] == fi]
                mu = float(f["p50"].mean())
                sd = float(((f["p90"] - f["p10"]) / Z_SPREAD).mean())
                return compute_policy(sku, store, mu, sd, row, sl)

            policies[f"forecast_q@{sl:.2f}"] = plan(fq)
        for name, (rop, qty) in policies.items():
            res = simulate(demand, rop, qty, on_hand0, lt, row)
            results.append({"policy": name, "store_id": store, "sku_id": sku, **res})
    df = pd.DataFrame(results)
    agg = df.groupby("policy").agg(
        demand=("demand", "sum"),
        served=("served", "sum"),
        stockout_days=("stockout_days", "sum"),
        days=("days", "sum"),
        avg_on_hand=("avg_on_hand", "sum"),
        holding_cost=("holding_cost", "sum"),
        ordering_cost=("ordering_cost", "sum"),
        lost_margin=("lost_margin", "sum"),
        total_cost=("total_cost", "sum"),
    )
    agg["fill_rate"] = agg["served"] / agg["demand"]
    agg["in_stock_rate"] = 1 - agg["stockout_days"] / agg["days"]
    cols = ["fill_rate", "in_stock_rate", "avg_on_hand", "holding_cost", "ordering_cost", "lost_margin", "total_cost"]
    return agg[cols].sort_values("total_cost")

"""Feature engineering for the global gradient-boosting model.

Design: a *direct* multi-step model. Every history feature is lagged by at least
MIN_LAG (=14) days, so a single model can forecast the next 14 days without feeding
its own predictions back in. Longer horizons are produced in 14-day blocks
(recursive over blocks, not over days), see `models.gbm`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .calendar import holiday_frame

MIN_LAG = 14
LAGS = (14, 21, 28, 35, 42, 364)
ROLL_WINDOWS = (7, 28, 91)

FEATURE_GROUPS: dict[str, list[str]] = {
    "series": ["store_code", "sku_code"],
    "history": [f"lag_{lag}" for lag in LAGS]
    + [f"roll_mean_{w}" for w in ROLL_WINDOWS]
    + ["roll_std_28", "stockout_rate_28", "lag_14_vs_28"],
    "calendar": ["dow", "month", "weekofyear", "doy_sin", "doy_cos", "dom"],
    "holiday": ["is_holiday", "pre_holiday", "days_to_holiday"],
    "promo_price": ["promo", "discount", "price_ratio", "days_since_promo"],
}
FEATURES: list[str] = [f for cols in FEATURE_GROUPS.values() for f in cols]
CATEGORICAL = ["store_code", "sku_code", "dow"]
EXPLAINABLE_GROUPS = ["history", "calendar", "holiday", "promo_price"]


def build_features(panel: pd.DataFrame, sku_order: list[str]) -> pd.DataFrame:
    """Add model features to a long panel (store_id, sku_id, date, sales, promo, discount, price, base_price).

    `sales` may be NaN for future rows. Stockout days are kept as features (that is what the
    shelf really sold) but should be excluded as training *targets* by the caller.
    """
    df = panel.sort_values(["store_id", "sku_id", "date"]).reset_index(drop=True)
    g = df.groupby(["store_id", "sku_id"], sort=False)
    y = g["sales"]
    for lag in LAGS:
        df[f"lag_{lag}"] = y.shift(lag)
    shifted = y.shift(MIN_LAG)
    sg = shifted.groupby([df["store_id"], df["sku_id"]], sort=False)
    for w in ROLL_WINDOWS:
        df[f"roll_mean_{w}"] = sg.transform(lambda s, w=w: s.rolling(w, min_periods=max(3, w // 3)).mean())
    df["roll_std_28"] = sg.transform(lambda s: s.rolling(28, min_periods=7).std())
    so = g["stockout"].shift(MIN_LAG) if "stockout" in df else pd.Series(0.0, index=df.index)
    df["stockout_rate_28"] = so.groupby([df["store_id"], df["sku_id"]], sort=False).transform(
        lambda s: s.rolling(28, min_periods=7).mean()
    )
    df["lag_14_vs_28"] = df["lag_14"] / (df["roll_mean_28"] + 1.0)

    d = df["date"]
    df["dow"] = d.dt.dayofweek
    df["month"] = d.dt.month
    df["dom"] = d.dt.day
    df["weekofyear"] = d.dt.isocalendar().week.astype(int).clip(upper=52)
    doy = d.dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    hol = holiday_frame(d)[["date", "is_holiday", "pre_holiday", "days_to_holiday"]]
    df = df.merge(hol, on="date", how="left")

    df["price_ratio"] = df["price"] / df["base_price"]
    promo_day = df["date"].where(df["promo"] > 0)
    last_promo = promo_day.groupby([df["store_id"], df["sku_id"]], sort=False).ffill()
    df["days_since_promo"] = ((df["date"] - last_promo).dt.days).clip(upper=60).fillna(60)

    df["store_code"] = df["store_id"].astype(int) - 1
    df["sku_code"] = df["sku_id"].map({s: i for i, s in enumerate(sku_order)}).astype(int)
    return df.sort_values(["store_id", "sku_id", "date"]).reset_index(drop=True)

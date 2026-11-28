"""Forecast service: fits models on the full history and serves per-series quantile forecasts."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Settings, get_settings
from .data import Dataset, future_promos, series_frame
from .features import MIN_LAG, build_features
from .models import MODEL_NAMES, QuantileForecast
from .models.baseline import seasonal_naive
from .models.ets import fit_ets
from .models.gbm import GBMQuantileModel

log = logging.getLogger(__name__)
HISTORY_DAYS_FOR_FEATURES = 400  # enough for lag_364 + rolling windows


@dataclass
class PromoOverride:
    """What-if promo: `discount` applied for `days` days starting `start_offset` days into the horizon."""

    discount: float
    start_offset: int = 0
    days: int = 7


@dataclass
class ForecastResult:
    sku_id: str
    store_id: int
    model: str
    dates: pd.DatetimeIndex
    q: QuantileForecast
    discount: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def to_records(self) -> list[dict]:
        return [
            {
                "date": d.strftime("%Y-%m-%d"),
                "p10": round(float(a), 2),
                "p50": round(float(b), 2),
                "p90": round(float(c), 2),
                "discount": round(float(x), 2),
            }
            for d, a, b, c, x in zip(self.dates, self.q.p10, self.q.p50, self.q.p90, self.discount)
        ]

    def summary(self) -> dict:
        return {
            "sku_id": self.sku_id,
            "store_id": self.store_id,
            "model": self.model,
            "horizon_days": len(self.dates),
            "start": self.dates[0].strftime("%Y-%m-%d"),
            "end": self.dates[-1].strftime("%Y-%m-%d"),
            "total_p10": round(float(self.q.p10.sum()), 1),
            "total_p50": round(float(self.q.p50.sum()), 1),
            "total_p90": round(float(self.q.p90.sum()), 1),
            "promo_days": int((self.discount > 0).sum()),
        }


def observed(series: pd.DataFrame) -> np.ndarray:
    """Sales with stockout days masked as NaN (censored observations)."""
    y = series["sales"].to_numpy(float).copy()
    y[series["stockout"].to_numpy() == 1] = np.nan
    return y


class ForecastEngine:
    def __init__(self, ds: Dataset, settings: Settings | None = None):
        self.ds = ds
        self.settings = settings or get_settings()
        self.sku_order = ds.sku_ids
        self._base_price = ds.skus.set_index("sku_id")["base_price"]
        self.gbm: GBMQuantileModel | None = None
        self.selection: dict[str, str] = self._load_selection()

    # ---- setup -----------------------------------------------------------------------
    def history_panel(self) -> pd.DataFrame:
        s = self.ds.sales.copy()
        s["base_price"] = s["sku_id"].map(self._base_price)
        return s

    def fit(self) -> ForecastEngine:
        feats = build_features(self.history_panel(), self.sku_order)
        self.gbm = GBMQuantileModel(self.settings.gbm_max_iter, self.settings.gbm_learning_rate).fit(feats)
        log.info("GBM fitted on %d rows", self.gbm.n_train_)
        return self

    def _load_selection(self) -> dict[str, str]:
        path = self.settings.artifacts_dir / "model_selection.json"
        if path.exists():
            try:
                return json.loads(path.read_text())["selection"]
            except (KeyError, ValueError):
                log.warning("could not parse %s", path)
        return {}

    def selected_model(self, sku: str, store: int) -> str:
        return self.selection.get(f"{sku}|{store}", "gbm")

    # ---- panels ----------------------------------------------------------------------
    def future_dates(self, horizon: int) -> pd.DatetimeIndex:
        return pd.date_range(self.ds.last_date + pd.Timedelta(days=1), periods=horizon, freq="D")

    def future_discount(self, sku: str, store: int, dates: pd.DatetimeIndex, override: PromoOverride | None):
        disc = future_promos(self.ds, sku, store, dates)
        if override is not None:
            lo = max(0, override.start_offset)
            disc[lo : lo + max(1, override.days)] = override.discount
        return disc

    def series_panel(self, sku: str, store: int, dates: pd.DatetimeIndex, disc: np.ndarray) -> pd.DataFrame:
        hist = series_frame(self.ds, sku, store).tail(HISTORY_DAYS_FOR_FEATURES).copy()
        base = float(self._base_price[sku])
        fut = pd.DataFrame(
            {
                "date": dates,
                "store_id": store,
                "sku_id": sku,
                "sales": np.nan,
                "stockout": 0,
                "promo": (disc > 0).astype(int),
                "discount": disc,
                "price": np.round(base * (1 - disc), 2),
            }
        )
        panel = pd.concat([hist, fut], ignore_index=True)
        panel["base_price"] = base
        return panel

    def gbm_future_features(
        self, pairs: list[tuple[str, int]], dates: pd.DatetimeIndex, discs: list[np.ndarray]
    ) -> pd.DataFrame:
        """Future-row features for several series at once.

        Horizons beyond MIN_LAG are filled block-wise: each 14-day block is predicted (P50)
        and written back as pseudo-history before the next block's lags are computed.
        """
        assert self.gbm is not None, "call fit() first"
        panel = pd.concat(
            [self.series_panel(sku, st, dates, d) for (sku, st), d in zip(pairs, discs)], ignore_index=True
        )
        panel = panel.sort_values(["store_id", "sku_id", "date"]).reset_index(drop=True)
        is_future = panel["date"] > self.ds.last_date
        for start in range(0, len(dates), MIN_LAG):
            block_dates = dates[start : start + MIN_LAG]
            feats = build_features(panel, self.sku_order)  # same row order as panel
            mask = feats["date"].isin(block_dates).to_numpy()
            panel.loc[mask, "sales"] = self.gbm.predict_median(feats[mask])
        feats = build_features(panel, self.sku_order)
        return feats[is_future.to_numpy()].reset_index(drop=True)

    # ---- public ----------------------------------------------------------------------
    def forecast(
        self,
        sku: str,
        store: int,
        horizon: int = 14,
        model: str = "auto",
        promo: PromoOverride | None = None,
    ) -> ForecastResult:
        return self.forecast_batch([(sku, store)], horizon, model, promo)[0]

    def forecast_batch(
        self,
        pairs: list[tuple[str, int]],
        horizon: int = 14,
        model: str = "auto",
        promo: PromoOverride | None = None,
    ) -> list[ForecastResult]:
        """Quantile forecasts for many (sku, store) series; GBM series are scored in one batch."""
        horizon = int(np.clip(horizon, 1, self.settings.max_horizon))
        if model != "auto" and model not in MODEL_NAMES:
            raise ValueError(f"unknown model {model!r}; choose from {MODEL_NAMES} or 'auto'")
        for sku, store in pairs:
            if sku not in self._base_price.index or store not in self.ds.store_ids:
                raise KeyError(f"unknown series {sku} @ store {store}")
        dates = self.future_dates(horizon)
        chosen, discs = [], []
        for sku, store in pairs:
            disc = self.future_discount(sku, store, dates, promo)
            m = self.selected_model(sku, store) if model == "auto" else model
            if promo is not None or (model == "auto" and disc.any()):
                # Only the causal-feature model can see planned or hypothetical promos; the
                # backtest winner (often ETS) is used for promo-free horizons.
                m = "gbm"
            chosen.append(m)
            discs.append(disc)
        results: list[ForecastResult | None] = [None] * len(pairs)
        gbm_idx = [i for i, m in enumerate(chosen) if m == "gbm"]
        if gbm_idx:
            feats = self.gbm_future_features([pairs[i] for i in gbm_idx], dates, [discs[i] for i in gbm_idx])
            p = self.gbm.predict(feats)
            feats = feats.assign(p10=p[:, 0], p50=p[:, 1], p90=p[:, 2])
            by_key = {k: g for k, g in feats.groupby(["sku_id", "store_id"], sort=False)}
            for i in gbm_idx:
                g = by_key[pairs[i]].sort_values("date")
                q = QuantileForecast(g["p10"].to_numpy(), g["p50"].to_numpy(), g["p90"].to_numpy())
                results[i] = ForecastResult(pairs[i][0], pairs[i][1], "gbm", dates, q, discs[i])
        for i, m in enumerate(chosen):
            if m == "gbm":
                continue
            sku, store = pairs[i]
            y = observed(series_frame(self.ds, sku, store))
            q = seasonal_naive(y, horizon) if m == "seasonal_naive" else fit_ets(y).forecast(horizon)
            results[i] = ForecastResult(sku, store, m, dates, q, discs[i])
        return results  # type: ignore[return-value]

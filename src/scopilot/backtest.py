"""Rolling-origin backtesting, metrics aggregation and automatic per-series model selection.

Folds: origins every `step` days, each forecasting the next `horizon` days, ending at the
last date of history. Because every GBM history feature is lagged >= 14 days, features are
computed once on the full history and the model is re-fitted per fold on rows <= origin:
predictions for (origin, origin + 14] only ever see data available at the origin.

Model selection is validated honestly: the winner per series is chosen on the *earlier*
folds and scored on the *final* fold, which it has never seen.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Settings, get_settings
from .data import Dataset
from .features import build_features
from .forecast import observed
from .metrics import bias, coverage, mase, mase_scale, scaled_pinball, wape
from .models import MODEL_NAMES
from .models.baseline import seasonal_naive
from .models.ets import fit_ets
from .models.gbm import GBMQuantileModel

log = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    predictions: pd.DataFrame  # fold, origin, store_id, sku_id, date, model, y, p10, p50, p90, scale
    folds: list[pd.Timestamp]
    horizon: int
    seconds: float


def run_backtest(
    ds: Dataset,
    settings: Settings | None = None,
    folds: int = 4,
    horizon: int = 14,
    step: int = 14,
    models: tuple[str, ...] = MODEL_NAMES,
) -> BacktestResult:
    settings = settings or get_settings()
    if horizon > 14:
        raise ValueError("backtest horizon is limited to the direct-model horizon (14 days)")
    t0 = time.perf_counter()
    last = ds.last_date
    origins = [last - pd.Timedelta(days=horizon + step * k) for k in reversed(range(folds))]
    sales = ds.sales.copy()
    sales["base_price"] = sales["sku_id"].map(ds.skus.set_index("sku_id")["base_price"])
    feats = build_features(sales, ds.sku_ids) if "gbm" in models else None

    rows = []
    for fi, origin in enumerate(origins):
        end = origin + pd.Timedelta(days=horizon)
        log.info("fold %d origin=%s", fi, origin.date())
        if feats is not None:
            gbm = GBMQuantileModel(settings.gbm_max_iter, settings.gbm_learning_rate)
            gbm.fit(feats, feats["date"] <= origin)
            test = feats[(feats["date"] > origin) & (feats["date"] <= end)]
            p = gbm.predict(test)
            out = test[["store_id", "sku_id", "date"]].copy()
            out["model"], out["p10"], out["p50"], out["p90"] = "gbm", p[:, 0], p[:, 1], p[:, 2]
            out["fold"] = fi
            rows.append(out)
        for (store, sku), g in sales.groupby(["store_id", "sku_id"], sort=False):
            hist = g[g["date"] <= origin]
            dates = g.loc[(g["date"] > origin) & (g["date"] <= end), "date"]
            y = observed(hist)
            for name in models:
                if name == "gbm":
                    continue
                q = seasonal_naive(y, horizon) if name == "seasonal_naive" else fit_ets(y).forecast(horizon)
                rows.append(
                    pd.DataFrame(
                        {"store_id": store, "sku_id": sku, "date": dates.values, "model": name,
                         "p10": q.p10, "p50": q.p50, "p90": q.p90, "fold": fi}
                    )
                )
    preds = pd.concat(rows, ignore_index=True)

    # actuals (censored days -> NaN) and per-series MASE scale from pre-backtest history
    act = sales[["store_id", "sku_id", "date", "sales", "stockout"]].copy()
    act["y"] = act["sales"].where(act["stockout"] == 0)
    scale = (
        sales[sales["date"] <= origins[0]]
        .groupby(["store_id", "sku_id"])
        .apply(lambda g: mase_scale(observed(g)), include_groups=False)
        .rename("scale")
        .reset_index()
    )
    preds = preds.merge(act[["store_id", "sku_id", "date", "y"]], on=["store_id", "sku_id", "date"])
    preds = preds.merge(scale, on=["store_id", "sku_id"])
    preds["origin"] = preds["fold"].map(dict(enumerate(origins)))
    return BacktestResult(preds, origins, horizon, time.perf_counter() - t0)


def _metric_row(g: pd.DataFrame) -> dict:
    per_series = g.groupby(["store_id", "sku_id"]).apply(
        lambda s: mase(s["y"], s["p50"], s["scale"].iloc[0]), include_groups=False
    )
    return {
        "MASE": float(per_series.mean()),
        "WAPE": wape(g["y"], g["p50"]),
        "bias": bias(g["y"], g["p50"]),
        "scaled_pinball": scaled_pinball(g["y"], {0.1: g["p10"], 0.5: g["p50"], 0.9: g["p90"]}),
        "coverage_80": coverage(g["y"], g["p10"], g["p90"]),
        "n_points": int(g["y"].notna().sum()),
    }


def summarize(preds: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({m: _metric_row(g) for m, g in preds.groupby("model")}).T


def series_scores(preds: pd.DataFrame) -> pd.DataFrame:
    """Mean MASE per (series, model, fold)."""
    return (
        preds.groupby(["store_id", "sku_id", "model", "fold"])
        .apply(lambda s: mase(s["y"], s["p50"], s["scale"].iloc[0]), include_groups=False)
        .rename("mase")
        .reset_index()
    )


def select_models(preds: pd.DataFrame, folds: list[int] | None = None) -> dict[str, str]:
    """Per-series winner by mean MASE over `folds` (default: all)."""
    sc = series_scores(preds)
    if folds is not None:
        sc = sc[sc["fold"].isin(folds)]
    mean = sc.groupby(["store_id", "sku_id", "model"])["mase"].mean().reset_index()
    mean["mase"] = mean["mase"].fillna(np.inf)
    best = mean.loc[mean.groupby(["store_id", "sku_id"])["mase"].idxmin()]
    return {f"{r.sku_id}|{r.store_id}": r.model for r in best.itertuples()}


def validated_selection(preds: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Select on folds[:-1], score the selection (and each single model) on the final fold."""
    folds = sorted(preds["fold"].unique())
    choice = select_models(preds, folds[:-1])
    last = preds[preds["fold"] == folds[-1]].copy()
    key = last["sku_id"] + "|" + last["store_id"].astype(str)
    sel = last[last["model"] == key.map(choice)].copy()
    sel["model"] = "auto_selected"
    table = summarize(pd.concat([last, sel], ignore_index=True))
    return table, choice


def save_selection(preds: pd.DataFrame, settings: Settings | None = None) -> dict[str, str]:
    """Final production selection uses all folds; written to artifacts/model_selection.json."""
    settings = settings or get_settings()
    choice = select_models(preds)
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    counts = pd.Series(choice).value_counts().to_dict()
    (settings.artifacts_dir / "model_selection.json").write_text(
        json.dumps({"counts": counts, "selection": dict(sorted(choice.items()))}, indent=2)
    )
    return choice

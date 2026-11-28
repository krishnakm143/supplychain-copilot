"""Forecast accuracy metrics. All functions ignore NaN actuals (censored stockout days)."""
from __future__ import annotations

import numpy as np

QUANTILES = (0.1, 0.5, 0.9)


def _valid(y, f):
    y, f = np.asarray(y, float), np.asarray(f, float)
    m = ~np.isnan(y) & ~np.isnan(f)
    return y[m], f[m]


def mase_scale(history: np.ndarray, m: int = 7) -> float:
    """In-sample MAE of the seasonal-naive forecast; the MASE denominator."""
    h = np.asarray(history, float)
    diffs = np.abs(h[m:] - h[:-m])
    diffs = diffs[~np.isnan(diffs)]
    scale = float(diffs.mean()) if diffs.size else 1.0
    return scale if scale > 1e-9 else 1.0


def mase(y, f, scale: float) -> float:
    y, f = _valid(y, f)
    return float(np.mean(np.abs(y - f)) / scale) if y.size else float("nan")


def wape(y, f) -> float:
    y, f = _valid(y, f)
    denom = np.sum(np.abs(y))
    return float(np.sum(np.abs(y - f)) / denom) if denom > 0 else float("nan")


def bias(y, f) -> float:
    """Signed total error relative to total actuals: >0 means over-forecasting."""
    y, f = _valid(y, f)
    denom = np.sum(np.abs(y))
    return float(np.sum(f - y) / denom) if denom > 0 else float("nan")


def pinball(y, f, q: float) -> float:
    y, f = _valid(y, f)
    if not y.size:
        return float("nan")
    diff = y - f
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def scaled_pinball(y, quantile_preds: dict[float, np.ndarray]) -> float:
    """Mean pinball loss over the quantiles, divided by mean actual (scale-free, comparable across SKUs)."""
    yv = np.asarray(y, float)
    mean_y = np.nanmean(yv) if np.any(~np.isnan(yv)) else np.nan
    if not mean_y or np.isnan(mean_y):
        return float("nan")
    return float(np.mean([pinball(y, quantile_preds[q], q) for q in quantile_preds]) / mean_y)


def coverage(y, lo, hi) -> float:
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    m = ~np.isnan(y)
    return float(np.mean((y[m] >= lo[m]) & (y[m] <= hi[m]))) if m.any() else float("nan")

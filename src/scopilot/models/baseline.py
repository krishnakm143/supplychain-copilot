"""Seasonal naive baseline (m=7) with empirical quantiles from k-week differences."""
from __future__ import annotations

import numpy as np

from . import QuantileForecast

M = 7


def _fill_censored(y: np.ndarray) -> np.ndarray:
    """Replace NaN (stockout) values by the same weekday one week earlier, falling back to the mean."""
    y = y.astype(float).copy()
    for t in np.flatnonzero(np.isnan(y)):
        if t >= M and not np.isnan(y[t - M]):
            y[t] = y[t - M]
    y[np.isnan(y)] = np.nanmean(y) if np.any(~np.isnan(y)) else 0.0
    return y


def seasonal_naive(y: np.ndarray, h: int, window: int = 182) -> QuantileForecast:
    """`y` is the observed history with NaN for censored days; returns an h-step quantile forecast."""
    y = _fill_censored(np.asarray(y, float))
    last_week = y[-M:]
    p50 = np.array([last_week[i % M] for i in range(h)])
    recent = y[-window:]
    p10 = np.empty(h)
    p90 = np.empty(h)
    for i in range(h):
        k = i // M + 1
        diffs = recent[k * M :] - recent[: -k * M]
        lo, hi = np.quantile(diffs, [0.1, 0.9]) if diffs.size else (0.0, 0.0)
        p10[i], p90[i] = p50[i] + lo, p50[i] + hi
    return QuantileForecast(p10, p50, p90)

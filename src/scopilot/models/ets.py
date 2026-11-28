"""Additive Holt-Winters (ETS(A,Ad,A)) with damped trend, implemented in numpy.

Parameters are chosen by grid search, evaluated *vectorised*: the smoothing recursion
runs once over the series with every candidate parameter set as a column, so a 90-point
grid costs about as much as a single fit. Censored (stockout) observations are treated
as missing: the state is propagated with the one-step forecast and no error is recorded.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from . import QuantileForecast

M = 7
_GRID = np.array(
    list(product([0.03, 0.08, 0.15, 0.3, 0.5], [0.0, 0.01, 0.05], [0.05, 0.15, 0.3], [0.9, 0.98]))
)


@dataclass
class ETSFit:
    alpha: float
    beta: float
    gamma: float
    phi: float
    level: float
    trend: float
    season: np.ndarray  # indexed by t % M
    n: int
    resid_q: tuple[float, float]
    sigma: float

    def forecast(self, h: int) -> QuantileForecast:
        steps = np.arange(1, h + 1)
        damp = np.cumsum(self.phi**steps)
        idx = (self.n - 1 + steps) % M
        p50 = self.level + damp * self.trend + self.season[idx]
        # Variance growth approximated with the simple-exponential-smoothing formula.
        mult = np.sqrt(1 + (steps - 1) * self.alpha**2)
        return QuantileForecast(p50 + self.resid_q[0] * mult, p50, p50 + self.resid_q[1] * mult)


def fit_ets(y: np.ndarray, window: int = 365) -> ETSFit:
    y = np.asarray(y, float)[-window:]
    n = len(y)
    A, B, G, P = (_GRID[:, i] for i in range(4))
    K = len(_GRID)
    start = y[: 2 * M]
    lvl0 = np.nanmean(start) if np.any(~np.isnan(start)) else np.nanmean(y)
    lvl0 = 0.0 if np.isnan(lvl0) else lvl0
    season = np.zeros((M, K))
    for j in range(M):
        vals = start[j::M]
        vals = vals[~np.isnan(vals)]
        season[j] = (vals.mean() - lvl0) if vals.size else 0.0
    level = np.full(K, lvl0)
    trend = np.zeros(K)
    errors = np.full((n, K), np.nan)
    for t in range(n):
        j = t % M
        fc = level + P * trend + season[j]
        yt = y[t]
        if np.isnan(yt):
            level, trend = level + P * trend, P * trend
            continue
        errors[t] = yt - fc
        new_level = A * (yt - season[j]) + (1 - A) * (level + P * trend)
        trend = B * (new_level - level) + (1 - B) * P * trend
        season[j] = G * (yt - new_level) + (1 - G) * season[j]
        level = new_level
    burn = 2 * M
    sse = np.nansum(errors[burn:] ** 2, axis=0)
    k = int(np.argmin(sse))
    e = errors[burn:, k]
    e = e[~np.isnan(e)]
    q = tuple(np.quantile(e, [0.1, 0.9])) if e.size else (0.0, 0.0)
    return ETSFit(
        alpha=float(A[k]), beta=float(B[k]), gamma=float(G[k]), phi=float(P[k]),
        level=float(level[k]), trend=float(trend[k]), season=season[:, k].copy(), n=n,
        resid_q=(float(q[0]), float(q[1])), sigma=float(e.std()) if e.size else 0.0,
    )


def ets_forecast(y: np.ndarray, h: int) -> QuantileForecast:
    return fit_ets(y).forecast(h)

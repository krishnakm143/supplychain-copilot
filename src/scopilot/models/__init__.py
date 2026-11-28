"""Forecasting models. All return P10/P50/P90 quantile forecasts."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class QuantileForecast:
    p10: np.ndarray
    p50: np.ndarray
    p90: np.ndarray

    def __post_init__(self) -> None:
        stack = np.sort(np.vstack([self.p10, self.p50, self.p90]), axis=0)  # no quantile crossing
        stack = np.clip(stack, 0.0, None)
        self.p10, self.p50, self.p90 = stack[0], stack[1], stack[2]

    def as_dict(self) -> dict[str, list[float]]:
        return {k: np.round(getattr(self, k), 2).tolist() for k in ("p10", "p50", "p90")}


MODEL_NAMES = ("seasonal_naive", "ets", "gbm")

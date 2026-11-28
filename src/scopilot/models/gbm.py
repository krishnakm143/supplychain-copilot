"""Global gradient-boosting quantile model (one model per quantile, shared across all series).

* Target is log1p(sales): the quantile loss is invariant to monotone transforms, so
  expm1(q-quantile of log1p(y)) is still the q-quantile of y, while the log scale lets a
  single model serve SKUs that sell 0.3/day and 50/day.
* Stockout days are dropped as *targets* (their sales are a censored lower bound of demand).
* No early stopping -> fully deterministic fits.
* No L2 leaf regularisation: with the quantile loss's constant hessian it suppresses every
  split for the low quantiles (P10 collapses to the baseline), a subtle sklearn gotcha.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..features import CATEGORICAL, FEATURES
from ..metrics import QUANTILES


class GBMQuantileModel:
    def __init__(self, max_iter: int = 250, learning_rate: float = 0.06, quantiles=QUANTILES):
        self.quantiles = tuple(quantiles)
        self.params = dict(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            early_stopping=False,
            categorical_features=CATEGORICAL,
            random_state=0,
        )
        self.models: dict[float, HistGradientBoostingRegressor] = {}
        self.n_train_ = 0

    def fit(self, feats: pd.DataFrame, mask: np.ndarray | pd.Series | None = None) -> GBMQuantileModel:
        df = feats if mask is None else feats[np.asarray(mask)]
        df = df[df["sales"].notna()]
        if "stockout" in df:
            df = df[df["stockout"] == 0]
        X, y = df[FEATURES], np.log1p(df["sales"].to_numpy(float))
        for q in self.quantiles:
            m = HistGradientBoostingRegressor(loss="quantile", quantile=q, **self.params)
            self.models[q] = m.fit(X, y)
        self.n_train_ = len(df)
        return self

    def predict(self, feats: pd.DataFrame) -> np.ndarray:
        """Return an (n, len(quantiles)) array on the original scale, sorted to avoid quantile crossing."""
        X = feats[FEATURES]
        preds = np.column_stack([np.expm1(self.models[q].predict(X)) for q in self.quantiles])
        return np.clip(np.sort(preds, axis=1), 0.0, None)

    def predict_median(self, feats: pd.DataFrame) -> np.ndarray:
        return np.clip(np.expm1(self.models[0.5].predict(feats[FEATURES])), 0.0, None)

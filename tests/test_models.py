import numpy as np
import pytest

from scopilot import metrics
from scopilot.backtest import run_backtest, select_models, summarize
from scopilot.models import QuantileForecast
from scopilot.models.baseline import seasonal_naive
from scopilot.models.ets import fit_ets


def test_metrics_known_values():
    y = np.array([10.0, 20.0, np.nan, 30.0])
    f = np.array([12.0, 18.0, 99.0, 30.0])
    assert metrics.wape(y, f) == pytest.approx(4 / 60)
    assert metrics.bias(y, f) == pytest.approx(0.0)
    assert metrics.mase(y, y, scale=2.0) == 0.0
    # pinball at q=0.9: under-forecast by 2 costs 1.8, over-forecast by 2 costs 0.2
    assert metrics.pinball([10.0], [8.0], 0.9) == pytest.approx(1.8)
    assert metrics.pinball([10.0], [12.0], 0.9) == pytest.approx(0.2)


def test_quantile_forecast_never_crosses():
    q = QuantileForecast(np.array([5.0, -1.0]), np.array([3.0, 2.0]), np.array([4.0, 1.0]))
    assert np.all(q.p10 <= q.p50) and np.all(q.p50 <= q.p90) and q.p10.min() >= 0


def test_seasonal_naive_repeats_last_week():
    y = np.tile(np.arange(7, dtype=float), 30)
    fc = seasonal_naive(y, 14)
    assert np.allclose(fc.p50, np.tile(np.arange(7), 2))


def test_ets_learns_weekly_pattern_and_tolerates_censoring():
    rng = np.random.default_rng(0)
    t = np.arange(400)
    y = 20 + 0.02 * t + 5 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 1, t.size)
    y[rng.choice(400, 30, replace=False)] = np.nan  # stockout days
    fit = fit_ets(y)
    fc = fit.forecast(14)
    truth = 20 + 0.02 * (t[-1] + 1 + np.arange(14)) + 5 * np.sin(2 * np.pi * (t[-1] + 1 + np.arange(14)) / 7)
    assert np.mean(np.abs(fc.p50 - truth)) < 1.5
    assert np.mean(np.abs(np.full(14, np.nanmean(y[-28:])) - truth)) > 2.5  # flat forecast is clearly worse


def test_backtest_and_selection(ds):
    bt = run_backtest(ds, folds=2, models=("seasonal_naive", "ets"))
    table = summarize(bt.predictions)
    assert set(table.index) == {"seasonal_naive", "ets"}
    assert table.loc["ets", "MASE"] < table.loc["seasonal_naive", "MASE"]
    choice = select_models(bt.predictions)
    assert len(choice) == 120 and set(choice.values()) <= {"seasonal_naive", "ets"}
    # no leakage: every prediction date lies strictly after its fold origin
    assert (bt.predictions["date"] > bt.predictions["origin"]).all()


def test_gbm_quantiles_are_ordered_and_informative(engine):
    fc = engine.forecast("SKU-01", 1, 28, model="gbm")
    assert len(fc.dates) == 28
    assert np.all(fc.q.p10 <= fc.q.p50) and np.all(fc.q.p50 <= fc.q.p90)
    # regression test: P10 must not collapse to zero for a fast mover
    assert fc.q.p10.mean() > 5


def test_unknown_series_raises(engine):
    with pytest.raises(KeyError):
        engine.forecast("SKU-99", 1)

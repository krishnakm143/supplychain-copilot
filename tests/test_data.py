import datetime as dt

import numpy as np

from scopilot.calendar import holiday_frame, holidays_for_year
from scopilot.data import generate


def test_generator_is_deterministic_and_complete():
    a, b = generate(3), generate(3)
    assert a.sales.equals(b.sales)
    s = a.sales
    assert s["sku_id"].nunique() == 30 and s["store_id"].nunique() == 4
    assert s["date"].nunique() == 731
    assert len(s) == 30 * 4 * 731


def test_stockouts_censor_demand(ds):
    s = ds.sales
    assert (s["sales"] <= s["demand"]).all()
    assert 0.03 < s["stockout"].mean() < 0.25
    # store 3 runs lean and must stock out more often than the others
    rates = s.groupby("store_id")["stockout"].mean()
    assert rates.idxmax() == 3


def test_intermittent_skus_are_mostly_zero(ds):
    slow = ds.skus.loc[ds.skus["intermittent"] == 1, "sku_id"]
    zero_share = (ds.sales[ds.sales["sku_id"].isin(slow)]["sales"] == 0).mean()
    assert zero_share > 0.4


def test_promotions_lift_sales(ds):
    s = ds.sales[ds.skus.set_index("sku_id").loc[ds.sales["sku_id"], "intermittent"].values == 0]
    lift = s.groupby("promo")["sales"].mean()
    assert lift[1] > 1.2 * lift[0]


def test_holiday_calendar_rules():
    h = holidays_for_year(2025)
    assert h[dt.date(2025, 11, 27)] == "thanksgiving"
    assert h[dt.date(2025, 11, 28)] == "black_friday"
    f = holiday_frame(np.array(["2025-12-24", "2025-12-25", "2025-07-01"], dtype="datetime64[ns]"))
    assert f.set_index("date").loc["2025-12-25", "holiday_mult"] < 0.5
    assert f["is_holiday"].tolist() == [1, 1, 0] or f["is_holiday"].sum() == 2

"""Retail holiday calendar used by both the data generator and the feature pipeline.

Holidays are computed by rule (e.g. "4th Thursday of November") so the same code
works for history and for any future forecast horizon.
"""
from __future__ import annotations

import datetime as dt
from functools import cache

import numpy as np
import pandas as pd

_EASTER = {
    2023: dt.date(2023, 4, 9),
    2024: dt.date(2024, 3, 31),
    2025: dt.date(2025, 4, 20),
    2026: dt.date(2026, 4, 5),
    2027: dt.date(2027, 3, 28),
}

# Demand multiplier on the holiday itself, and on the 1-2 days leading into it.
HOLIDAY_EFFECTS: dict[str, tuple[float, float]] = {
    "new_years_day": (0.70, 1.00),
    "super_bowl": (1.35, 1.15),
    "easter": (0.80, 1.25),
    "memorial_day": (1.20, 1.10),
    "independence_day": (1.30, 1.20),
    "labor_day": (1.15, 1.10),
    "halloween": (1.25, 1.15),
    "thanksgiving": (0.55, 1.45),
    "black_friday": (1.60, 1.00),
    "christmas_eve": (1.40, 1.30),
    "christmas": (0.15, 1.00),
    "new_years_eve": (1.30, 1.10),
}


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    """n-th `weekday` (Mon=0) of a month; n=-1 means the last one."""
    if n > 0:
        first = dt.date(year, month, 1)
        offset = (weekday - first.weekday()) % 7
        return first + dt.timedelta(days=offset + 7 * (n - 1))
    nxt = dt.date(year + (month == 12), month % 12 + 1, 1)
    last = nxt - dt.timedelta(days=1)
    return last - dt.timedelta(days=(last.weekday() - weekday) % 7)


@cache
def holidays_for_year(year: int) -> dict[dt.date, str]:
    thanksgiving = _nth_weekday(year, 11, 3, 4)
    days = {
        dt.date(year, 1, 1): "new_years_day",
        _nth_weekday(year, 2, 6, 2): "super_bowl",
        _nth_weekday(year, 5, 0, -1): "memorial_day",
        dt.date(year, 7, 4): "independence_day",
        _nth_weekday(year, 9, 0, 1): "labor_day",
        dt.date(year, 10, 31): "halloween",
        thanksgiving: "thanksgiving",
        thanksgiving + dt.timedelta(days=1): "black_friday",
        dt.date(year, 12, 24): "christmas_eve",
        dt.date(year, 12, 25): "christmas",
        dt.date(year, 12, 31): "new_years_eve",
    }
    if year in _EASTER:
        days[_EASTER[year]] = "easter"
    return days


def holiday_frame(dates: pd.DatetimeIndex | pd.Series) -> pd.DataFrame:
    """Per-date holiday features: name, flag, multiplier, pre-holiday flag, days to nearest holiday."""
    idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(dates).unique())).sort_values()
    years = range(idx.min().year - 1, idx.max().year + 2)
    all_h: dict[dt.date, str] = {}
    for y in years:
        all_h.update(holidays_for_year(y))
    h_dates = np.array(sorted(pd.Timestamp(d).value for d in all_h), dtype="int64")
    names, mult, pre, dist = [], [], [], []
    for ts in idx:
        d = ts.date()
        name = all_h.get(d, "")
        names.append(name)
        m = HOLIDAY_EFFECTS[name][0] if name else 1.0
        p = 0
        for k in (1, 2):
            nxt = all_h.get(d + dt.timedelta(days=k))
            if nxt and not name:
                m = max(m, HOLIDAY_EFFECTS[nxt][1] if k == 1 else 1 + (HOLIDAY_EFFECTS[nxt][1] - 1) / 2)
                p = 1
        mult.append(m)
        pre.append(p)
        delta_days = (h_dates - ts.value) / 86_400e9
        dist.append(float(delta_days[np.argmin(np.abs(delta_days))]))
    return pd.DataFrame(
        {
            "date": idx,
            "holiday": names,
            "is_holiday": [int(bool(n)) for n in names],
            "pre_holiday": pre,
            "days_to_holiday": np.clip(dist, -14, 14),
            "holiday_mult": mult,
        }
    )

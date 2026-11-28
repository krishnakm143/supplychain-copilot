"""Deterministic synthetic retail data: 30 SKUs x 4 stores x 2 years of daily sales.

The generator models the effects a real demand planner fights with:

* level + linear trend per SKU, store size multipliers, idiosyncratic store/SKU affinity
* weekly and yearly seasonality that differ by category
* a rule-based holiday calendar (spikes before Thanksgiving/Christmas, closures on Christmas day)
* promotions with price elasticity and a post-promo "pantry loading" dip
* negative-binomial noise; five slow movers with intermittent (mostly zero) demand
* an inventory simulation with an imperfect (s, Q) policy and supplier delays, so that
  stockouts *censor* observed sales (sales = min(demand, on_hand))

`demand` (true, uncensored) is kept as an oracle column for the inventory simulation and
for sanity checks only; models are trained on `sales` like they would be in production.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .calendar import holiday_frame
from .config import Settings, get_settings

log = logging.getLogger(__name__)

HISTORY_START = "2024-01-01"
HISTORY_END = "2025-12-31"
PLAN_DAYS = 56  # promo plan published for the next 8 weeks

STORES = {
    1: {"name": "Downtown", "size": 1.00, "safety": 0.60},
    2: {"name": "Riverside", "size": 0.75, "safety": 0.60},
    3: {"name": "Airport Plaza", "size": 1.25, "safety": 0.10},  # runs lean -> more stockouts
    4: {"name": "Hillcrest", "size": 0.55, "safety": 0.60},
}

# Mon..Sun multipliers and yearly seasonality (amplitude, peak day-of-year).
CATEGORIES = {
    "beverages": {"weekly": [0.90, 0.88, 0.90, 0.95, 1.10, 1.25, 1.02], "amp": 0.30, "peak": 200},
    "snacks": {"weekly": [0.85, 0.85, 0.90, 0.95, 1.15, 1.30, 1.00], "amp": 0.15, "peak": 350},
    "frozen": {"weekly": [0.92, 0.90, 0.92, 0.98, 1.05, 1.20, 1.03], "amp": 0.25, "peak": 190},
    "household": {"weekly": [0.95, 0.95, 0.98, 1.00, 1.02, 1.10, 1.00], "amp": 0.05, "peak": 90},
    "personal_care": {"weekly": [0.97, 0.97, 0.98, 1.00, 1.03, 1.08, 0.97], "amp": 0.08, "peak": 150},
    "grocery": {"weekly": [0.90, 0.88, 0.92, 0.98, 1.08, 1.22, 1.02], "amp": 0.12, "peak": 330},
}

SKU_NAMES = [
    ("Sparkling Water 12pk", "beverages"), ("Cold Brew Coffee", "beverages"),
    ("Orange Juice 1L", "beverages"), ("Energy Drink", "beverages"),
    ("Kombucha Ginger", "beverages"), ("Craft Root Beer", "beverages"),
    ("Sea Salt Chips", "snacks"), ("Trail Mix", "snacks"), ("Dark Chocolate Bar", "snacks"),
    ("Pretzel Twists", "snacks"), ("Protein Bar", "snacks"), ("Holiday Cookie Tin", "snacks"),
    ("Vanilla Ice Cream", "frozen"), ("Frozen Pizza", "frozen"), ("Veggie Dumplings", "frozen"),
    ("Frozen Berries", "frozen"), ("Dish Soap", "household"), ("Paper Towels 6pk", "household"),
    ("Laundry Pods", "household"), ("Trash Bags", "household"), ("Toothpaste", "personal_care"),
    ("Shampoo", "personal_care"), ("Sunscreen SPF50", "personal_care"), ("Hand Soap", "personal_care"),
    ("Olive Oil 1L", "grocery"), ("Pasta 500g", "grocery"), ("Basmati Rice 2kg", "grocery"),
    ("Peanut Butter", "grocery"), ("Saffron 1g", "grocery"), ("Canned Tomatoes", "grocery"),
]
# Slow movers (0-based index): niche items with intermittent, mostly-zero daily demand.
INTERMITTENT = {4, 5, 22, 26, 28}


@dataclass
class Dataset:
    sales: pd.DataFrame
    skus: pd.DataFrame
    inventory: pd.DataFrame
    promo_plan: pd.DataFrame
    stores: pd.DataFrame

    @property
    def last_date(self) -> pd.Timestamp:
        return self.sales["date"].max()

    @property
    def sku_ids(self) -> list[str]:
        return self.skus["sku_id"].tolist()

    @property
    def store_ids(self) -> list[int]:
        return self.stores["store_id"].tolist()


def sku_id(i: int) -> str:
    return f"SKU-{i + 1:02d}"


def _promo_calendar(rng: np.random.Generator, dates: pd.DatetimeIndex, n_skus: int) -> pd.DataFrame:
    """Chain-wide promo events per SKU; each store opts in with p=0.85."""
    rows = []
    for i in range(n_skus):
        n_events = int(rng.integers(5, 10))  # over ~2.15 years incl. plan horizon
        starts = np.sort(rng.choice(len(dates) - 15, size=n_events, replace=False))
        last_end = -999
        for s in starts:
            if s < last_end + 21:  # keep promos for the same SKU apart
                continue
            dur = int(rng.integers(7, 15))
            disc = float(rng.choice([0.10, 0.15, 0.20, 0.25, 0.30]))
            for store in STORES:
                if rng.random() < 0.85:
                    rows.append((sku_id(i), store, dates[s], dates[s + dur - 1], disc))
            last_end = s + dur
    return pd.DataFrame(rows, columns=["sku_id", "store_id", "start", "end", "discount"])


def _expand_promos(cal: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily (date, store, sku) -> discount for every promo day."""
    parts = []
    for r in cal.itertuples(index=False):
        d = pd.date_range(r.start, r.end)
        parts.append(pd.DataFrame({"date": d, "store_id": r.store_id, "sku_id": r.sku_id, "discount": r.discount}))
    if not parts:
        return pd.DataFrame(columns=["date", "store_id", "sku_id", "discount"])
    out = pd.concat(parts, ignore_index=True)
    return out[out["date"].isin(dates)].drop_duplicates(["date", "store_id", "sku_id"])


def generate(seed: int = 7) -> Dataset:
    rng = np.random.default_rng(seed)
    hist = pd.date_range(HISTORY_START, HISTORY_END, freq="D")
    future = pd.date_range(hist[-1] + pd.Timedelta(days=1), periods=PLAN_DAYS, freq="D")
    all_dates = hist.append(future)
    n_skus = len(SKU_NAMES)

    # --- SKU master -------------------------------------------------------------------
    skus = []
    for i, (name, cat) in enumerate(SKU_NAMES):
        slow = i in INTERMITTENT
        price = float(np.round(rng.uniform(1.5, 14.0), 2))
        skus.append(
            {
                "sku_id": sku_id(i),
                "name": name,
                "category": cat,
                "base_price": price,
                "unit_cost": float(np.round(price * rng.uniform(0.45, 0.7), 2)),
                "order_cost": float(np.round(rng.uniform(20, 60), 2)),
                "holding_rate": 0.25,  # annual holding cost as a fraction of unit cost
                "lead_time_days": int(rng.integers(3, 11)),
                "lead_time_std": float(np.round(rng.uniform(0.5, 2.0), 2)),
                "base_demand": float(rng.uniform(0.25, 1.2) if slow else rng.uniform(8, 55)),
                "trend": float(rng.uniform(-0.10, 0.30)),
                "elasticity": float(rng.uniform(1.2, 3.0)),
                "intermittent": int(slow),
            }
        )
    sku_df = pd.DataFrame(skus)

    # --- promotions (history + published plan) ------------------------------------------
    cal = _promo_calendar(rng, all_dates, n_skus)
    # Demo hook: a deep January promo on SKU-12 makes "why did the forecast jump?" interesting.
    cal = cal[~((cal.sku_id == "SKU-12") & (cal.end >= future[0]))]
    demo = pd.DataFrame(
        [("SKU-12", s, future[4], future[13], 0.30) for s in STORES],
        columns=cal.columns,
    )
    cal = pd.concat([cal, demo], ignore_index=True)
    promos = _expand_promos(cal, all_dates)

    hol = holiday_frame(all_dates).set_index("date")
    t_years = (np.arange(len(hist))) / 365.25
    doy = hist.dayofyear.values
    dow = hist.dayofweek.values

    frames = []
    for _, sku in sku_df.iterrows():
        cat = CATEGORIES[sku.category]
        weekly = np.asarray(cat["weekly"])[dow]
        yearly = 1 + cat["amp"] * np.cos(2 * np.pi * (doy - cat["peak"]) / 365.25)
        if sku["name"] == "Holiday Cookie Tin":  # strongly seasonal novelty item
            yearly = 1 + 1.6 * np.exp(-0.5 * ((doy - 352) / 14.0) ** 2)
        if sku["name"] == "Sunscreen SPF50":
            yearly = 0.4 + 1.2 * np.exp(-0.5 * ((doy - 190) / 40.0) ** 2)
        hmult = hol.loc[hist, "holiday_mult"].values
        for store_id, store in STORES.items():
            affinity = float(rng.lognormal(0.0, 0.15))
            p = promos[(promos.sku_id == sku.sku_id) & (promos.store_id == store_id)]
            disc = pd.Series(0.0, index=hist)
            disc.loc[p.loc[p.date.isin(hist), "date"]] = p.loc[p.date.isin(hist), "discount"].values
            disc = disc.values
            on_promo = disc > 0
            uplift = (1 - disc) ** (-sku.elasticity)
            # post-promo dip: customers stocked up
            ended = np.r_[False, on_promo[:-1] & ~on_promo[1:]]
            dip = np.ones(len(hist))
            for e in np.flatnonzero(ended):
                dip[e : e + 7] *= 0.85
            mu = (
                sku.base_demand * store["size"] * affinity
                * (1 + sku.trend * t_years) * weekly * yearly * hmult * uplift * dip
            )
            mu = np.maximum(mu, 0.01)
            size = 0.6 if sku.intermittent else 9.0
            demand = rng.negative_binomial(size, size / (size + mu))

            sales, on_hand_hist, end_state = _simulate_inventory(
                rng, demand, sku, store["size"] * affinity, store["safety"]
            )
            frames.append(
                pd.DataFrame(
                    {
                        "date": hist,
                        "store_id": store_id,
                        "sku_id": sku.sku_id,
                        "sales": sales,
                        "on_hand": on_hand_hist,
                        "stockout": (on_hand_hist == 0).astype(int),
                        "promo": on_promo.astype(int),
                        "discount": disc,
                        "price": np.round(sku.base_price * (1 - disc), 2),
                        "demand": demand,
                    }
                )
            )
            end_state.update({"store_id": store_id, "sku_id": sku.sku_id})
            frames[-1].attrs["end"] = end_state

    sales = pd.concat(frames, ignore_index=True)
    inventory = pd.DataFrame([f.attrs["end"] for f in frames])[
        ["store_id", "sku_id", "on_hand", "on_order", "order_eta_days"]
    ]
    plan = cal[cal.end >= future[0]].copy()
    plan["start"] = plan["start"].clip(lower=future[0])
    plan = plan.sort_values(["start", "sku_id", "store_id"]).reset_index(drop=True)
    stores = pd.DataFrame(
        [{"store_id": k, "name": v["name"], "size_index": v["size"]} for k, v in STORES.items()]
    )
    sku_out = sku_df.drop(columns=["base_demand", "trend", "elasticity"])
    return Dataset(sales=sales, skus=sku_out, inventory=inventory, promo_plan=plan, stores=stores)


def _simulate_inventory(rng, demand, sku, scale, safety):
    """(s, Q) policy run by a planner who ignores seasonality/promos -> realistic stockouts."""
    est = max(sku.base_demand * scale, 0.2)
    lt = int(sku.lead_time_days)
    s = est * lt * (1 + safety)
    q = max(np.ceil(est * 7 * rng.uniform(1.0, 2.0)), 2)
    on_hand = int(np.ceil(s + q))
    pipeline: list[tuple[int, int]] = []  # (arrival_day, qty)
    sales = np.zeros(len(demand), dtype=int)
    oh = np.zeros(len(demand), dtype=int)
    for t, d in enumerate(demand):
        arrived = sum(qty for day, qty in pipeline if day == t)
        pipeline = [(day, qty) for day, qty in pipeline if day != t]
        on_hand += arrived
        sold = min(int(d), on_hand)
        on_hand -= sold
        sales[t], oh[t] = sold, on_hand
        position = on_hand + sum(qty for _, qty in pipeline)
        if position <= s:
            delay = lt * (3 if rng.random() < 0.08 else 1)  # occasional supplier disruption
            delay = max(1, int(round(delay + rng.normal(0, sku.lead_time_std))))
            pipeline.append((t + delay, int(q)))
    n = len(demand)
    on_order = sum(qty for _, qty in pipeline)
    eta = min((day - n + 1 for day, _ in pipeline), default=-1)
    return sales, oh, {"on_hand": int(on_hand), "on_order": int(on_order), "order_eta_days": int(max(eta, -1))}


# --- persistence ------------------------------------------------------------------------
FILES = {
    "sales": "sales.csv.gz",
    "skus": "skus.csv",
    "inventory": "inventory.csv",
    "promo_plan": "promo_plan.csv",
    "stores": "stores.csv",
}


def save(ds: Dataset, data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for attr, fname in FILES.items():
        df: pd.DataFrame = getattr(ds, attr)
        df.to_csv(data_dir / fname, index=False, float_format="%.4g")


def _read(data_dir: Path) -> Dataset:
    sales = pd.read_csv(data_dir / FILES["sales"], parse_dates=["date"])
    plan = pd.read_csv(data_dir / FILES["promo_plan"], parse_dates=["start", "end"])
    return Dataset(
        sales=sales.sort_values(["store_id", "sku_id", "date"]).reset_index(drop=True),
        skus=pd.read_csv(data_dir / FILES["skus"]),
        inventory=pd.read_csv(data_dir / FILES["inventory"]),
        promo_plan=plan,
        stores=pd.read_csv(data_dir / FILES["stores"]),
    )


def load_dataset(settings: Settings | None = None) -> Dataset:
    settings = settings or get_settings()
    return _load_cached(str(settings.data_dir), settings.seed)


@lru_cache(maxsize=4)
def _load_cached(data_dir: str, seed: int) -> Dataset:
    path = Path(data_dir)
    if not all((path / f).exists() for f in FILES.values()):
        log.info("sample data missing in %s - generating (seed=%s)", path, seed)
        save(generate(seed), path)
    return _read(path)


def series_frame(ds: Dataset, sku: str, store: int) -> pd.DataFrame:
    s = ds.sales
    out = s[(s.sku_id == sku) & (s.store_id == store)].sort_values("date")
    if out.empty:
        raise KeyError(f"unknown series {sku} @ store {store}")
    return out.reset_index(drop=True)


def future_promos(ds: Dataset, sku: str, store: int, dates: pd.DatetimeIndex) -> np.ndarray:
    """Discount per future date from the published promo plan (0 when no promo)."""
    disc = np.zeros(len(dates))
    plan = ds.promo_plan
    rows = plan[(plan.sku_id == sku) & (plan.store_id == store)]
    for r in rows.itertuples(index=False):
        mask = (dates >= r.start) & (dates <= r.end)
        disc[mask] = np.maximum(disc[mask], r.discount)
    return disc

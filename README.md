# Supply Chain Copilot

**Demand forecasting and inventory optimization, with a natural-language analyst agent that answers using numbers it actually computed.**

[![CI](https://github.com/krishnakm143/supplychain-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/krishnakm143/supplychain-copilot/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Ask *"Which SKUs will stock out in the next 2 weeks in store 3?"* or *"Why did the forecast for SKU-12 jump?"*. A LangGraph agent sends the question to the right tool (stockout risk, quantile forecast, Shapley driver attribution, what-if promo simulation, reorder planning or a historical query). It then answers with numbers taken from the tool output, and a grounding check rejects any number that is not in that output.

---

> **LLM providers:** set `GROQ_API_KEY` (free tier, `openai/gpt-oss-120b`, used first) or `ANTHROPIC_API_KEY` (Claude). `LLM_PROVIDER` picks one, `LLM_OFFLINE=1` forces offline. The Claude instructions below apply to either key.

## Why this matters

Retailers lose revenue in two ways: lost sales when shelves are empty, and cash tied up in stock that doesn't move. Most of this comes down to three problems:

1. **Forecasts are point estimates.** Safety stock needs to know how uncertain demand is. This project forecasts P10/P50/P90 quantiles and builds the inventory policy from them.
2. **History is censored.** On a stockout day, recorded sales are lower than real demand. Training on those days teaches the model to under-forecast exactly where it hurts most. Here, stockout days are dropped as training targets, and ETS treats them as missing values.
3. **Planners can't query the models.** A category manager won't open a notebook to find out why a forecast moved. The agent gives them the answer in plain language, and every number in it comes from a tool's output.

## Features

| Area | What's implemented |
|---|---|
| **Synthetic data** | 30 SKUs x 4 stores x 731 days (87,720 rows), deterministic (seed 7). Includes trend, category-specific weekly and yearly seasonality, a rule-based holiday calendar, promos with price elasticity and post-promo dip, negative-binomial noise, 5 intermittent slow movers, and an (s,Q) inventory simulation with supplier delays that **censors sales** (11.4% stockout days; store 3 runs lean). |
| **Forecasting** | Seasonal naive baseline (empirical k-week quantiles). **Holt-Winters ETS(A,Ad,A) in pure numpy**, with a vectorised 90-point grid search and censoring-aware recursion. **Global HistGradientBoosting quantile model** (P10/P50/P90) on lag, rolling, calendar, holiday, promo and price features, trained on a log1p target. Direct 14-day model, extended block-recursively up to 56 days. |
| **Evaluation** | Rolling-origin backtest with MASE, WAPE, bias, scaled pinball loss and 80% interval coverage. Censored days are excluded from scoring. |
| **Model selection** | Automatic per-series winner by MASE, validated on a final fold it never saw. Planned promos switch the series to the causal GBM. |
| **Inventory** | Safety stock (demand + lead-time variability), reorder point and EOQ from forecast quantiles. Stockout probability with projected stockout date and an "order-by" date. Lost-sales simulation compares policies under common random numbers. |
| **Explainability** | Exact **Shapley values over feature groups** (history, calendar, holiday, promo/price). Only 2^4 = 16 batched model calls; additive by construction. |
| **What-if** | Re-scores the GBM with a hypothetical discount. Reports unit uplift, revenue, margin change and the change in stockout risk. |
| **Agent** | LangGraph `plan -> tool -> answer`. Claude planner with structured output, falling back to a deterministic keyword router. Entities are validated against the catalogue. A numeric grounding check falls back to template answers when needed. |
| **Serving** | FastAPI (`/health`, `/forecast`, `/reorder-plan`, `/stockout-risk`, `/ask`) and a CLI (`scopilot backtest`, `scopilot ask "..."`, ...). Docker image runs as a non-root user. |
| **Offline-first** | Runs fully without an API key. The same code path uses Claude (`claude-opus-5-5`) when `ANTHROPIC_API_KEY` is set. |

## Architecture

```mermaid
flowchart LR
    subgraph Data
        G[Synthetic generator<br/>demand, promos, holidays,<br/>censoring inventory sim] --> D[(data/*.csv)]
    end
    subgraph Forecasting
        D --> F[Feature pipeline<br/>lags >= 14d, rolling, calendar,<br/>holiday, promo/price]
        F --> GBM[HistGBR quantile<br/>P10 / P50 / P90]
        D --> ETS[Holt-Winters ETS<br/>numpy, vectorised grid]
        D --> SN[Seasonal naive]
        GBM & ETS & SN --> BT[Rolling-origin backtest<br/>MASE / WAPE / bias / pinball]
        BT --> SEL[(model_selection.json)]
        SEL --> ENG[ForecastEngine]
        GBM --> ENG
    end
    subgraph Decisions
        ENG --> INV[Safety stock / ROP / EOQ<br/>stockout risk]
        ENG --> SHAP[Shapley group attribution]
        ENG --> WI[What-if promo]
    end
    subgraph Agent[LangGraph analyst agent]
        Q([question]) --> P{plan<br/>Claude or keyword router}
        P --> T1[stockout_risk] & T2[forecast] & T3[explain] & T4[what_if] & T5[reorder] & T6[query_data]
        T1 & T2 & T3 & T4 & T5 & T6 --> A[answer<br/>LLM + grounding check<br/>or template]
    end
    INV & SHAP & WI & ENG -.-> Agent
    A --> API[FastAPI / CLI]
```

## Quickstart

### Offline (no API key needed)

```bash
git clone https://github.com/krishnakm143/supplychain-copilot.git
cd supplychain-copilot
make install            # pip install -e ".[dev]"
make test               # 60 tests, fully offline
python -m scopilot.evaluate          # backtest + selection + inventory sim + routing eval

scopilot ask "Which SKUs will stock out in the next 2 weeks in store 3?"
scopilot ask "Why did the forecast for SKU-12 jump?"
scopilot ask "What if we run a 20% promo on SKU-07 in store 2?"
scopilot forecast --sku SKU-07 --store 2 --horizon 28
scopilot reorder-plan --store 3
scopilot serve          # http://127.0.0.1:8000/docs
```

The sample data ships in `data/`. `scopilot generate-data --seed 7` regenerates it byte-for-byte.

### With Claude

```bash
cp .env.example .env    # set ANTHROPIC_API_KEY=...
export $(grep -v '^#' .env | xargs)
scopilot ask "Store 3 looks thin on snacks - what is about to run out and what should I order?" --json
```

With a key, the planner and the answer writer use `claude-opus-5-5` through `scopilot/llm.py` with structured outputs. If the API call fails, or the answer cites a number the tool didn't return, the agent falls back to the deterministic path automatically.

### Docker

```bash
docker compose up --build     # API on :8000, non-root user, healthcheck on /health
```

## API examples

```bash
# Quantile forecast (auto model selection; planned promos force the causal GBM)
curl -s localhost:8000/forecast -H 'content-type: application/json' \
  -d '{"sku_id": "SKU-12", "store_id": 1, "horizon_days": 7}'

# Same, with a hypothetical promo: 25% off for the first 7 days
curl -s localhost:8000/forecast -H 'content-type: application/json' \
  -d '{"sku_id": "SKU-07", "store_id": 2, "promo": {"discount_pct": 25, "start_offset": 0, "days": 7}}'

# Reorder plan for store 3 at a 95% service level, order lines only
curl -s localhost:8000/reorder-plan -H 'content-type: application/json' \
  -d '{"store_id": 3, "service_level": 0.95, "only_orders": true}'

# Stockout risk (probability >= 0.5) for the next 14 days
curl -s localhost:8000/stockout-risk -H 'content-type: application/json' \
  -d '{"store_id": 3, "horizon_days": 14}'

# Natural-language question
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Why did the forecast for SKU-12 jump?"}'
```

## Sample output

These were captured offline (keyword router + template answers), as of the last history date, 2025-12-31.

```text
$ scopilot ask "Why did the forecast for SKU-12 jump?"
[intent=explain sku=SKU-12 store=None answer=template llm=offline-heuristic]

For SKU-12 (all stores) the model expects 2672.6 units in 2026-01-01..2026-01-14 vs 1987.9 for
2025-12-18..2025-12-31 (actual sales 2158.0), a change of +684.7 units (+34.4%). Shapley attribution
by feature group: promotions & price +858.6, calendar & seasonality (weekday, month, day-of-year)
-156.7, holidays -85.2, recent sales level (lags / rolling means) +68.0. Main driver: promotions &
price. The forecast window contains 40 promo store-days at an average 30.0% discount versus 0 in the
reference window.
```

```text
$ scopilot ask "Which SKUs will stock out in the next 2 weeks in store 3?"
16 of 30 SKU-store combinations in store 3 are likely (>=50%) to stock out in the next 14 days,
assuming no new purchase orders beyond those already open. Most urgent: SKU-12 (store 3): 0 on hand
vs P50 demand 732.3, stockout probability 100%, projected to run out on 2026-01-01, order by
2025-12-25; SKU-30 (store 3): 0 on hand vs P50 demand 613.6, ...
```

```text
$ scopilot ask "What if we run a 20% promo on SKU-07 in store 2?"
A 20.0% promo on SKU-07 (store 2) during 2026-01-01..2026-01-07 lifts expected units over 14 days
from 365.6 to 442.5 (+21.0%), revenue 3937.37 -> 4168.23, margin change -160.80. Inventory impact:
store 2 stockout risk 12% -> 72%.
```

`POST /ask` also returns the structured `plan`, the raw tool `result`, `answer_source`, `grounded`, and a per-node `trace` with latencies.

## Evaluation (real numbers, `python -m scopilot.evaluate`)

**Setup:** 4 rolling origins, each with a 14-day horizon, covering the last 56 days of history. 120 series, 5,799 uncensored scored points per model. MASE is scaled by the in-sample seasonal-naive (m=7) MAE and averaged over series. Scaled pinball is the mean pinball loss over P10/P50/P90 divided by the mean actual. The full backtest, including 4 GBM refits, ran in 34 s on 4 shared vCPUs.

### Forecast accuracy (all folds)

| Model | MASE | WAPE | Bias | Scaled pinball | P10-P90 coverage (target 80%) |
|---|---|---|---|---|---|
| Seasonal naive | 1.140 | 48.7% | +2.7% | 0.158 | 79.9% |
| Holt-Winters ETS (numpy) | 0.894 | 37.1% | +2.2% | **0.120** | 78.9% |
| **GBM quantile (global)** | **0.804** | **34.2%** | -6.2% | 0.121 | 81.8% |

- The GBM cuts MASE by **29%** and WAPE by **14.5 points** versus the seasonal naive baseline.
- On the five **intermittent SKUs** the GBM's advantage is larger: MASE **0.644** vs 0.885 (ETS) and 1.013 (naive), with scaled pinball 0.355 vs 0.419 and 0.512.
- The GBM's -6% bias is expected. Its P50 is a *median*, and for right-skewed retail demand the median sits below the mean. The inventory layer uses the full quantile spread, not P50 alone.

### Auto model selection (validated)

Winners are chosen on folds 1-3 and scored on fold 4, which they never saw (2025-12-18..12-31, the hardest window because of the holidays):

| | MASE | WAPE | Bias | Scaled pinball | Coverage |
|---|---|---|---|---|---|
| **Auto-selected** | **0.882** | 38.9% | **-0.3%** | 0.132 | 67.6% |
| GBM only | 0.894 | 38.6% | -3.8% | 0.131 | 67.5% |
| ETS only | 0.938 | 40.9% | +3.4% | 0.134 | 76.6% |
| Seasonal naive | 1.095 | 48.7% | +1.8% | 0.157 | 80.9% |

Production selection over all folds: GBM 97 series, ETS 23. Selection gives the best MASE and nearly removes bias. One weakness: across the Christmas window the GBM's intervals are too narrow (67.6% coverage vs the 80% target). See the roadmap.

### Inventory policy simulation

Setup: lost sales, **true (uncensored) demand**, policies re-planned at each fold origin, and identical lead-time draws for every policy. Totals across all 120 series over 56 days:

| Policy | Fill rate | In-stock days | Holding $ | Ordering $ | Lost margin $ | **Total cost $** |
|---|---|---|---|---|---|---|
| **Forecast quantiles @ 98%** | **93.4%** | 94.2% | 7,886 | 12,525 | 37,081 | **57,492** |
| Forecast quantiles @ 95% | 93.3% | 93.9% | 7,678 | 12,274 | 38,429 | 58,381 |
| History std (textbook) @ 98% | 92.9% | 93.9% | 7,427 | 10,433 | 40,949 | 58,809 |
| History std (textbook) @ 95% | 92.5% | 93.7% | 7,263 | 10,299 | 42,279 | 59,841 |
| Naive (mean x lead time, no SS) | 89.4% | 91.7% | 6,674 | 9,919 | 62,411 | 79,004 |

At the same 95% target, the forecast-quantile policy loses **9.1% less margin** than the textbook policy and costs **2.4% less** in total. Against the no-safety-stock baseline, total cost drops by **26%**. Even the best policy only reaches a 93% fill rate. Lead times run 3-10 days with occasional 3x supplier delays, and the simulation starts from the real (lean) inventory position.

### Agent routing

The keyword fallback router scores **100% intent accuracy and 100% entity (SKU + store) accuracy** on 30 labelled questions (`data/agent_eval.jsonl`). These questions include product names ("Frozen Pizza"), store names ("Airport Plaza") and word numbers ("two weeks"). I wrote this set myself, so the score is optimistic. The planner falls back to this router whenever the LLM is unavailable.

## Design decisions and trade-offs

- **Direct 14-day GBM, not recursive day by day.** Every history feature is lagged by at least 14 days, so one model forecasts the whole 14-day horizon without feeding its own predictions back in. It also lets the backtest compute features once and refit per fold without leakage (a test asserts this). Horizons up to 56 days are filled in 14-day blocks. The cost is losing the most recent 13 days of signal.
- **log1p target with quantile loss.** Quantiles survive monotone transforms, so `expm1(q(log1p y))` is still the q-quantile. A single global model can then serve SKUs selling 0.3 units/day and 50 units/day.
- **No L2 regularisation on the quantile GBM.** With the quantile loss's constant hessian, `l2_regularization` suppressed every split for P10, which collapsed to the baseline (zero). A regression test now guards this.
- **Censoring.** Stockout days are excluded as GBM targets, treated as missing in the ETS recursion, and excluded from scoring. The synthetic `demand` column is used only by the inventory simulator, never by the models.
- **ETS in numpy with a vectorised grid.** All 90 parameter combinations run through the recursion together, as columns. A fit takes about 5 ms per series, with no statsmodels dependency.
- **Selection plus a promo override.** Univariate models can't see a planned promotion. When the horizon contains a promo, `auto` switches to the GBM. Otherwise the backtest winner is used.
- **Shapley over four feature groups instead of SHAP over about 30 features.** Exact Shapley on four groups costs 16 batched predictions, is additive by construction (a test checks this), and gives planners categories they understand ("promotions & price +858 units").
- **Stockout risk assumes no new orders.** It answers "what happens if we do nothing" and reports an *order-by* date (projected stockout date minus lead time). Daily errors are treated as independent, which understates the uncertainty of cumulative demand.
- **Grounded answers.** The LLM only sees the tool's JSON. Every number in its answer must match a number in that JSON, allowing for rounding and percent scaling. If one doesn't, the template answer is returned instead, and `answer_source` records why.

## Project structure

```text
supplychain-copilot/
├── src/scopilot/
│   ├── data.py            # deterministic synthetic generator + loaders
│   ├── calendar.py        # rule-based retail holiday calendar
│   ├── features.py        # lag/rolling/calendar/holiday/promo features (min lag 14)
│   ├── models/
│   │   ├── baseline.py    # seasonal naive + empirical quantiles
│   │   ├── ets.py         # Holt-Winters ETS(A,Ad,A), numpy, vectorised grid
│   │   └── gbm.py         # HistGBR quantile models (P10/P50/P90)
│   ├── metrics.py         # MASE, WAPE, bias, pinball, coverage
│   ├── backtest.py        # rolling origin, summaries, validated model selection
│   ├── forecast.py        # ForecastEngine: batch forecasts, promo overrides
│   ├── inventory.py       # SS/ROP/EOQ, stockout risk, reorder plan, policy simulator
│   ├── explain.py         # exact Shapley attribution over feature groups
│   ├── scenario.py        # what-if promo
│   ├── agent/             # LangGraph graph, planner schema, keyword router, tools
│   ├── llm.py             # Claude client with heuristic fallback
│   ├── service.py         # process-wide container (data + fitted engine + agent)
│   ├── api.py             # FastAPI app
│   ├── cli.py             # `scopilot` CLI
│   └── evaluate.py        # end-to-end evaluation report
├── data/                  # sample data (generated, seed 7) + agent routing eval set
├── artifacts/             # model_selection.json, metrics.json (written by evaluate/backtest)
├── tests/                 # 60 tests: data, models, inventory, agent, API
├── Dockerfile · docker-compose.yml · Makefile · .github/workflows/ci.yml
```

## Roadmap

- Calibrate the quantiles with conformal residual scaling per series, to fix the 67% holiday-window coverage.
- Add Croston/TSB and an intermittent-aware selector for slow movers.
- Use cumulative-demand quantiles (sample paths) instead of the independence assumption in stockout risk.
- Add multi-echelon support (DC to stores) and MOQ / case-pack constraints in the reorder plan.
- Persist fitted models (joblib) and refit on a schedule instead of at API start-up.
- Build an LLM-judge eval set for answer quality when Claude is used, alongside the routing eval.

## License

MIT, see [LICENSE](LICENSE).

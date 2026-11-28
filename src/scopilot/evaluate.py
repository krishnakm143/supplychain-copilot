"""End-to-end evaluation: forecast backtest, model selection, inventory simulation, agent routing.

    python -m scopilot.evaluate [--folds 4] [--skip-inventory]

Prints markdown tables and writes artifacts/metrics.json + artifacts/model_selection.json.
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import pandas as pd

from .agent.router import keyword_route
from .backtest import run_backtest, save_selection, summarize, validated_selection
from .config import get_settings
from .data import load_dataset
from .inventory import compare_policies


def _md(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = [df.index.name or ""] + list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        vals = [floatfmt.format(v) if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join([str(idx), *vals]) + " |")
    return "\n".join(lines)


def routing_accuracy(path) -> dict:
    ds = load_dataset()
    names = ds.skus.set_index("sku_id")["name"].to_dict()
    stores = ds.stores.set_index("store_id")["name"].to_dict()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    intent_ok = entity_ok = 0
    misses = []
    for r in rows:
        p = keyword_route(r["question"], names, stores)
        ok_i = p.intent == r["intent"]
        ok_e = p.sku_id == r.get("sku_id") and p.store_id == r.get("store_id")
        intent_ok += ok_i
        entity_ok += ok_e
        if not (ok_i and ok_e):
            misses.append({"question": r["question"], "got": [p.intent, p.sku_id, p.store_id]})
    n = len(rows)
    return {"n": n, "intent_accuracy": intent_ok / n, "entity_accuracy": entity_ok / n, "misses": misses}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--skip-inventory", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    settings = get_settings()
    ds = load_dataset(settings)
    s = ds.sales
    print(f"# Supply Chain Copilot evaluation\n\nData: {s.store_id.nunique()} stores x {s.sku_id.nunique()} SKUs x "
          f"{s.date.nunique()} days = {len(s):,} rows; stockout (censored) days {s.stockout.mean():.1%}\n")

    bt = run_backtest(ds, settings, folds=args.folds)
    overall = summarize(bt.predictions)
    print(f"## Rolling-origin backtest ({args.folds} folds x {bt.horizon}-day horizon, {bt.seconds:.0f}s)\n")
    print(_md(overall.drop(columns="n_points")), "\n")
    sel_table, _ = validated_selection(bt.predictions)
    print("## Auto model selection (chosen on earlier folds, scored on the final unseen fold)\n")
    print(_md(sel_table.drop(columns="n_points")), "\n")
    choice = save_selection(bt.predictions, settings)
    counts = pd.Series(choice).value_counts().to_dict()
    print(f"Production selection (all folds): {counts}\n")
    slow = set(ds.skus.loc[ds.skus.intermittent == 1, "sku_id"])
    inter = bt.predictions[bt.predictions.sku_id.isin(slow)]
    inter_tbl = summarize(inter)[["MASE", "scaled_pinball", "coverage_80"]]
    print("## Intermittent SKUs only\n")
    print(_md(inter_tbl), "\n")

    metrics: dict = {
        "data": {"rows": int(len(s)), "stockout_rate": float(s.stockout.mean())},
        "backtest": overall.round(4).to_dict(orient="index"),
        "selection_holdout": sel_table.round(4).to_dict(orient="index"),
        "selection_counts": {k: int(v) for k, v in counts.items()},
        "intermittent": inter_tbl.round(4).to_dict(orient="index"),
    }
    if not args.skip_inventory:
        t0 = time.perf_counter()
        pol = compare_policies(ds, bt.predictions)
        print(f"## Inventory policy simulation (lost sales, true demand, re-planned each fold; {time.perf_counter() - t0:.0f}s)\n")
        print(_md(pol, "{:,.3f}"), "\n")
        metrics["inventory"] = pol.round(4).to_dict(orient="index")

    routing = routing_accuracy(settings.data_dir / "agent_eval.jsonl")
    print(f"## Agent routing (keyword fallback, {routing['n']} labelled questions)\n")
    print(f"intent accuracy {routing['intent_accuracy']:.1%}, entity accuracy {routing['entity_accuracy']:.1%}")
    for m in routing["misses"]:
        print("  miss:", m)
    metrics["agent_routing"] = routing
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    (settings.artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    return metrics


if __name__ == "__main__":
    main()

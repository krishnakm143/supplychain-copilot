"""Command line interface: `scopilot <command>`."""
from __future__ import annotations

import argparse
import json
import logging
import sys

import pandas as pd


def _print_df(df: pd.DataFrame, n: int = 15) -> None:
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df.head(n).to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="scopilot", description="Supply Chain Copilot")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate-data", help="(re)generate the deterministic synthetic dataset")
    g.add_argument("--seed", type=int, default=7)

    b = sub.add_parser("backtest", help="rolling-origin backtest + model selection")
    b.add_argument("--folds", type=int, default=4)
    b.add_argument("--horizon", type=int, default=14)

    f = sub.add_parser("forecast", help="quantile forecast for one SKU/store")
    f.add_argument("--sku", required=True)
    f.add_argument("--store", type=int, required=True)
    f.add_argument("--horizon", type=int, default=14)
    f.add_argument("--model", default="auto")

    r = sub.add_parser("reorder-plan", help="safety stock / ROP / EOQ order recommendations")
    r.add_argument("--store", type=int)
    r.add_argument("--service-level", type=float, default=0.95)

    k = sub.add_parser("risk", help="stockout risk over the next N days")
    k.add_argument("--store", type=int)
    k.add_argument("--horizon", type=int, default=14)

    a = sub.add_parser("ask", help="ask the analyst agent a question")
    a.add_argument("question")
    a.add_argument("--json", action="store_true", help="print the full structured response")

    s = sub.add_parser("serve", help="run the FastAPI server")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if args.cmd == "generate-data":
        from .config import get_settings
        from .data import generate, save

        settings = get_settings()
        ds = generate(args.seed)
        save(ds, settings.data_dir)
        print(f"wrote {len(ds.sales):,} sales rows to {settings.data_dir}")
        return 0

    if args.cmd == "backtest":
        from .backtest import run_backtest, save_selection, summarize, validated_selection
        from .data import load_dataset

        ds = load_dataset()
        bt = run_backtest(ds, folds=args.folds, horizon=args.horizon)
        print(f"Backtest: {args.folds} folds x {args.horizon} days ({bt.seconds:.0f}s)\n")
        print(summarize(bt.predictions).round(3).to_string(), "\n")
        table, _ = validated_selection(bt.predictions)
        print("Selection validated on final fold:\n" + table.round(3).to_string())
        choice = save_selection(bt.predictions)
        print("\nSaved artifacts/model_selection.json:", pd.Series(choice).value_counts().to_dict())
        return 0

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("scopilot.api:app", host=args.host, port=args.port)
        return 0

    from .service import get_copilot

    cp = get_copilot()
    if args.cmd == "forecast":
        fc = cp.engine.forecast(args.sku, args.store, args.horizon, args.model)
        print(json.dumps(fc.summary(), indent=2))
        _print_df(pd.DataFrame(fc.to_records()), 60)
    elif args.cmd == "reorder-plan":
        from .inventory import reorder_plan

        df = reorder_plan(cp.engine, args.store, service_level=args.service_level)
        cols = ["sku_id", "store_id", "mu_daily", "safety_stock", "reorder_point", "eoq",
                "inventory_position", "order_qty", "order_value"]
        _print_df(df[cols], 30)
    elif args.cmd == "risk":
        from .inventory import stockout_risk

        _print_df(stockout_risk(cp.engine, args.store, args.horizon), 30)
    elif args.cmd == "ask":
        out = cp.agent.ask(args.question)
        if args.json:
            print(json.dumps(out, indent=2, default=str))
        else:
            print(f"[intent={out['intent']} sku={out['plan']['sku_id']} store={out['plan']['store_id']} "
                  f"answer={out['answer_source']} llm={out['llm_mode']}]\n")
            print(out["answer"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

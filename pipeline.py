"""
Main pipeline orchestrator.

Usage:
    python pipeline.py              # full run (fetches prices if not cached)
    python pipeline.py --no-fetch   # skip yfinance download, use cached prices

Outputs:
    prices/          OHLCV CSVs per ticker
    signals_parsed.json
    trades.csv
    technicals.csv
    report.txt       Human-readable summary of all findings
"""

import sys
import io
import json
import argparse
from pathlib import Path
from io import StringIO

# Force UTF-8 output on Windows so emoji/special chars don't crash cp1252
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd

ROOT = Path(__file__).parent

# ── step imports ─────────────────────────────────────────────────────────────
from parse_signals  import load_messages, parse_signals
from fetch_prices   import fetch_all, load_cached
from match_trades   import match, save_trades
from audit          import run_audit, print_audit
from technicals     import run_technicals, print_summary, TECHNICALS_FILE


def run(no_fetch: bool = False) -> None:
    sep = "=" * 70

    # ── Step 1: parse ─────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("STEP 1 — Parse WhatsApp chat")
    print(sep)
    chat_file = ROOT / "_chat.txt"
    msgs      = load_messages(chat_file)
    signals   = parse_signals(msgs)
    buys  = [s for s in signals if s["type"] == "BUY"]
    sells = [s for s in signals if s["type"] == "SELL"]
    print(f"  Messages parsed : {len(msgs)}")
    print(f"  BUY signals     : {len(buys)}")
    print(f"  SELL signals    : {len(sells)}")
    print(f"  Unique tickers  : {len({s['ticker'] for s in buys if s.get('ticker')})}")

    sigs_file = ROOT / "signals_parsed.json"
    sigs_file.write_text(json.dumps(signals, indent=2, default=str))
    print(f"  -> signals_parsed.json")

    # ── Step 2: prices ────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("STEP 2 — Fetch historical prices")
    print(sep)
    if no_fetch:
        prices = load_cached()
        print(f"  Using cached prices for {len(prices)} tickers.")
    else:
        prices = fetch_all(signals, force=False)

    # ── Step 3: match trades ──────────────────────────────────────────────────
    print(f"\n{sep}")
    print("STEP 3 — Match buy->sell trades (FIFO per ticker)")
    print(sep)
    trades      = match(signals, prices)
    trades_file = ROOT / "trades.csv"
    trades_df   = save_trades(trades, trades_file)
    closed  = trades_df[trades_df["status"] == "closed"]
    open_   = trades_df[trades_df["status"] == "open"]
    print(f"  Total trades : {len(trades_df)}")
    print(f"  Closed       : {len(closed)}")
    print(f"  Open         : {len(open_)}")
    print(f"  -> trades.csv")

    if not closed.empty and "pnl_market_pct" in closed.columns:
        c = closed["pnl_market_pct"].dropna()
        print(f"\n  Closed trade P&L (market prices):")
        print(f"    n={len(c)}  mean={c.mean():.1f}%  median={c.median():.1f}%  "
              f"win%={100*(c>0).mean():.0f}%")
        print(f"    Best: {c.max():.1f}%   Worst: {c.min():.1f}%")

    if not closed.empty and "pnl_stated_pct" in closed.columns:
        s = closed["pnl_stated_pct"].dropna()
        print(f"\n  Closed trade P&L (stated prices from chat):")
        print(f"    n={len(s)}  mean={s.mean():.1f}%  median={s.median():.1f}%  "
              f"win%={100*(s>0).mean():.0f}%")

    # Top 10 and bottom 10 closed trades
    if not closed.empty and "pnl_market_pct" in closed.columns:
        ranked = closed.sort_values("pnl_market_pct", ascending=False)
        print(f"\n  Top 10 closed trades (by market P&L):")
        cols = ["ticker", "entry_dt", "exit_dt", "hold_days", "entry_market", "exit_market", "pnl_market_pct"]
        cols = [c for c in cols if c in ranked.columns]
        print(ranked[cols].head(10).to_string(index=False))
        print(f"\n  Bottom 10 closed trades (by market P&L):")
        print(ranked[cols].tail(10).to_string(index=False))

    # ── Step 4a: audit ────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("STEP 4a — Data-completeness audit")
    print(sep)
    audit_results = run_audit(signals, trades_df)
    print_audit(audit_results)

    # ── Step 4b: technicals ───────────────────────────────────────────────────
    print(f"\n{sep}")
    print("STEP 4b — Technical conditions at entry")
    print(sep)
    tech_df = run_technicals(signals, prices)
    tech_df.to_csv(TECHNICALS_FILE, index=False)
    print_summary(tech_df)
    print(f"  -> technicals.csv")

    # ── Final report ──────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("PIPELINE COMPLETE")
    print(sep)
    print(f"  signals_parsed.json  — {len(signals)} raw signal records")
    print(f"  trades.csv           — {len(trades_df)} trade records")
    print(f"  technicals.csv       — {len(tech_df)} entry-condition records")
    print(f"  prices/              — {len(prices)} tickers cached")

    _save_report(signals, trades_df, tech_df, audit_results)
    print(f"  report.txt           — human-readable full output")


def _save_report(signals, trades_df, tech_df, audit_results):
    buf = StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf

    try:
        print("=== TRADING SIGNAL ANALYSIS REPORT ===\n")

        buys  = [s for s in signals if s["type"] == "BUY"]
        sells = [s for s in signals if s["type"] == "SELL"]
        print(f"BUY signals : {len(buys)}")
        print(f"SELL signals: {len(sells)}")

        if not trades_df.empty and "pnl_market_pct" in trades_df.columns:
            closed = trades_df[trades_df["status"] == "closed"]["pnl_market_pct"].dropna()
            open_  = trades_df[trades_df["status"] == "open"]["pnl_market_pct"].dropna()
            print(f"\nClosed trades: n={len(closed)} mean={closed.mean():.1f}% win%={100*(closed>0).mean():.0f}%")
            print(f"Open trades  : n={len(open_)}  mean={open_.mean():.1f}%  win%={100*(open_>0).mean():.0f}%")

        print_audit(audit_results)
        print_summary(tech_df)

    finally:
        sys.stdout = old_stdout

    report_text = buf.getvalue()
    (ROOT / "report.txt").write_text(report_text, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-fetch", action="store_true", help="Skip yfinance download")
    args = parser.parse_args()
    run(no_fetch=args.no_fetch)

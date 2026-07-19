"""
Step 3 — FIFO buy->sell matching.

Rules:
- Per ticker, match buy[0]->sell[0], buy[1]->sell[1], etc. (chronological FIFO).
- "sell half" creates a 50% partial exit; a synthetic open position remains.
- Sells with no ticker are skipped.
- Open buys (no sell found) are marked status=open; exit_price uses the last
  available close price, flagged as estimated.
- Entry/exit prices come from the *stated* signal price (what the operator posted),
  NOT from market data — we compare these to market prices in the audit step.
"""

from __future__ import annotations
import json
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd

SIGNALS_FILE = Path(__file__).parent / "signals_parsed.json"
TRADES_FILE  = Path(__file__).parent / "trades.csv"


def load_signals(path: Path) -> list[dict]:
    return json.loads(path.read_text())


def nearest_market_price(
    ticker: str,
    dt_str: str,
    prices: dict[str, pd.DataFrame],
    field: str = "Close",
    direction: str = "forward",   # forward = next trading day on/after dt
) -> float | None:
    df = prices.get(ticker)
    if df is None or df.empty:
        return None
    dt = pd.Timestamp(dt_str[:10])
    if direction == "forward":
        subset = df[df.index >= dt]
    else:
        subset = df[df.index <= dt]
    if subset.empty:
        return None
    row = subset.iloc[0] if direction == "forward" else subset.iloc[-1]
    val = row.get(field, row.get("Close"))
    return float(val) if val is not None else None


def match(signals: list[dict], prices: dict[str, pd.DataFrame]) -> list[dict]:
    buys: dict[str, list[dict]]  = {}
    sells: dict[str, list[dict]] = {}

    for s in signals:
        ticker = s.get("ticker")
        if not ticker:
            continue
        if s["type"] == "BUY":
            buys.setdefault(ticker, []).append(s)
        elif s["type"] == "SELL":
            sells.setdefault(ticker, []).append(s)

    trades = []

    for ticker, buy_list in buys.items():
        # Sort both lists chronologically before matching
        buy_list  = sorted(buy_list,  key=lambda s: s.get("dt") or "")
        sell_queue = sorted(sells.get(ticker, []), key=lambda s: s.get("dt") or "")

        open_positions: list[dict] = []

        for buy in buy_list:
            entry_price = buy["price"]
            entry_dt    = buy["dt"]
            entry_mkt   = nearest_market_price(ticker, entry_dt, prices, "Open")

            base = {
                "ticker":       ticker,
                "entry_dt":     entry_dt,
                "entry_stated": entry_price,
                "entry_market": entry_mkt,
                "target_low":   buy.get("target_low"),
                "target_high":  buy.get("target_high"),
                "buy_raw":      buy.get("raw", "")[:120],
            }

            # Find the first sell that comes AFTER this buy (strict chronological FIFO)
            matched_sell = None
            for i, sell in enumerate(sell_queue):
                if (sell.get("dt") or "") > (entry_dt or ""):
                    matched_sell = sell
                    sell_queue.pop(i)   # consume it
                    break

            if matched_sell:
                sell        = matched_sell
                fraction    = sell.get("fraction", "all")
                exit_stated = sell["price"]
                exit_dt     = sell["dt"]
                exit_mkt    = nearest_market_price(ticker, exit_dt, prices, "Close")

                pnl_stated = (exit_stated / entry_price - 1) * 100 if entry_price else None
                pnl_market = (exit_mkt / entry_mkt - 1) * 100 if (entry_mkt and exit_mkt) else None

                hold_days = None
                if entry_dt and exit_dt:
                    hold_days = (pd.Timestamp(exit_dt[:10]) - pd.Timestamp(entry_dt[:10])).days

                trade = {**base,
                    "exit_dt":        exit_dt,
                    "exit_stated":    exit_stated,
                    "exit_market":    exit_mkt,
                    "fraction":       fraction,
                    "pnl_stated_pct": round(pnl_stated, 2) if pnl_stated is not None else None,
                    "pnl_market_pct": round(pnl_market, 2) if pnl_market is not None else None,
                    "hold_days":      hold_days,
                    "status":         "closed",
                    "exit_estimated": False,
                    "sell_raw":       sell.get("raw", "")[:120],
                }
                trades.append(trade)

                if fraction == "half":
                    open_positions.append({**base, "fraction": "half_remainder"})
            else:
                # No chronologically-later sell found — open position
                open_positions.append({**base, "fraction": "all"})

        # Resolve open positions with last available price
        for op in open_positions:
            last_price = nearest_market_price(ticker, "2099-01-01", prices, "Close", "backward")
            pnl_open = (last_price / op["entry_market"] - 1) * 100 if (last_price and op.get("entry_market")) else None
            trade = {**op,
                "exit_dt":        None,
                "exit_stated":    None,
                "exit_market":    last_price,
                "pnl_stated_pct": None,
                "pnl_market_pct": round(pnl_open, 2) if pnl_open is not None else None,
                "hold_days":      None,
                "status":         "open",
                "exit_estimated": True,
                "sell_raw":       "",
            }
            trades.append(trade)

    return trades


def save_trades(trades: list[dict], path: Path) -> pd.DataFrame:
    df = pd.DataFrame(trades)
    col_order = [
        "ticker", "status", "entry_dt", "exit_dt", "hold_days",
        "entry_stated", "entry_market", "exit_stated", "exit_market",
        "pnl_stated_pct", "pnl_market_pct", "fraction", "exit_estimated",
        "target_low", "target_high", "buy_raw", "sell_raw",
    ]
    df = df[[c for c in col_order if c in df.columns]]
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    from fetch_prices import load_cached
    sigs   = load_signals(SIGNALS_FILE)
    prices = load_cached()
    trades = match(sigs, prices)
    df     = save_trades(trades, TRADES_FILE)
    print(f"Trades matched: {len(df)}  (closed={len(df[df.status=='closed'])}, open={len(df[df.status=='open'])})")
    print(df[["ticker","status","entry_stated","exit_stated","pnl_stated_pct","hold_days"]].head(20).to_string())

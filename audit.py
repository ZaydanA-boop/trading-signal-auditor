"""
Step 4a — Data-completeness audit and bias detection.

Checks:
1. Sell coverage rate — what % of buy tickers ever get a sell signal.
2. Winner-only bias — closed trades P&L vs open/unmatched P&L distribution.
3. Stated-vs-actual — claimed % gains in sell messages vs calculated market gains.
4. Orphan sells — sells posted with no preceding buy for that ticker.
5. Rapid re-entry after loss — time gap between a losing close and the next buy.
"""

from __future__ import annotations
import re
import json
from pathlib import Path
from collections import defaultdict
import pandas as pd

SIGNALS_FILE = Path(__file__).parent / "signals_parsed.json"
TRADES_FILE  = Path(__file__).parent / "trades.csv"


# ── helpers ──────────────────────────────────────────────────────────────────

def extract_claimed_pct(text: str) -> float | None:
    """Pull the first explicit % figure from a sell message, e.g. '50% profit'."""
    m = re.search(r"(\d{1,3})\s*%", text)
    if m:
        val = float(m.group(1))
        return val if val < 500 else None   # sanity cap
    return None


def describe(series: pd.Series, label: str) -> str:
    s = series.dropna()
    if s.empty:
        return f"{label}: no data"
    return (
        f"{label}: n={len(s)}  mean={s.mean():.1f}%  "
        f"median={s.median():.1f}%  "
        f"win%={100*( s > 0).mean():.0f}%  "
        f"min={s.min():.1f}%  max={s.max():.1f}%"
    )


# ── audit ─────────────────────────────────────────────────────────────────────

def run_audit(signals: list[dict], trades_df: pd.DataFrame) -> dict:
    results = {}

    # ── 1. sell coverage ──────────────────────────────────────────────────────
    buy_tickers  = {s["ticker"] for s in signals if s["type"] == "BUY" and s.get("ticker")}
    sell_tickers = {s["ticker"] for s in signals if s["type"] == "SELL" and s.get("ticker")}
    covered      = buy_tickers & sell_tickers
    uncovered    = buy_tickers - sell_tickers

    results["sell_coverage"] = {
        "buy_tickers_total":    len(buy_tickers),
        "tickers_with_sell":    len(covered),
        "tickers_never_sold":   len(uncovered),
        "coverage_rate_pct":    round(100 * len(covered) / len(buy_tickers), 1) if buy_tickers else 0,
        "never_sold_examples":  sorted(uncovered)[:20],
    }

    # ── 2. winner-only bias ───────────────────────────────────────────────────
    if not trades_df.empty and "pnl_market_pct" in trades_df.columns:
        closed = trades_df[trades_df["status"] == "closed"]["pnl_market_pct"].dropna()
        open_  = trades_df[trades_df["status"] == "open"]["pnl_market_pct"].dropna()

        results["winner_only_bias"] = {
            "closed_trades_desc":  describe(closed, "closed"),
            "open_trades_desc":    describe(open_,  "open (unrealised)"),
            "closed_win_rate_pct": round(100 * (closed > 0).mean(), 1) if not closed.empty else None,
            "open_win_rate_pct":   round(100 * (open_ > 0).mean(), 1) if not open_.empty else None,
            "note": (
                "If open_win_rate << closed_win_rate, sells are being posted selectively on winners. "
                "The open bucket represents positions the operator never explicitly closed."
            ),
        }

    # ── 3. stated-vs-actual ───────────────────────────────────────────────────
    sell_sigs = [s for s in signals if s["type"] == "SELL" and s.get("raw")]
    claimed, actual_for_claimed = [], []

    for s in sell_sigs:
        claimed_pct = extract_claimed_pct(s.get("raw", ""))
        if claimed_pct is None:
            continue
        ticker = s.get("ticker")
        if not ticker or trades_df.empty:
            claimed.append({"claimed": claimed_pct, "actual": None, "raw": s["raw"][:80]})
            continue
        match = trades_df[
            (trades_df["ticker"] == ticker) &
            (trades_df["status"] == "closed") &
            (trades_df["exit_dt"].str[:10] == (s["dt"] or "")[:10])
        ]
        actual_pnl = match["pnl_market_pct"].iloc[0] if not match.empty else None
        claimed.append({"claimed": claimed_pct, "actual": actual_pnl, "raw": s["raw"][:80]})

    paired = [(r["claimed"], r["actual"]) for r in claimed if r["actual"] is not None]
    if paired:
        df_sv = pd.DataFrame(paired, columns=["claimed", "actual"])
        df_sv["diff"] = df_sv["claimed"] - df_sv["actual"]
        results["stated_vs_actual"] = {
            "paired_samples":      len(df_sv),
            "mean_claimed_pct":    round(df_sv["claimed"].mean(), 1),
            "mean_actual_pct":     round(df_sv["actual"].mean(), 1),
            "mean_overstatement":  round(df_sv["diff"].mean(), 1),
            "note": "Positive overstatement = claimed gains exceed market-calculated gains.",
        }
    else:
        results["stated_vs_actual"] = {"paired_samples": 0, "note": "No date-matched pairs found."}

    results["stated_vs_actual"]["all_claimed"] = claimed[:30]   # first 30 for manual review

    # ── 4. orphan sells ───────────────────────────────────────────────────────
    buy_dt_by_ticker: dict[str, list[pd.Timestamp]] = defaultdict(list)
    for s in signals:
        if s["type"] == "BUY" and s.get("ticker") and s.get("dt"):
            buy_dt_by_ticker[s["ticker"]].append(pd.Timestamp(s["dt"]))

    orphans = []
    for s in signals:
        if s["type"] != "SELL" or not s.get("ticker") or not s.get("dt"):
            continue
        ticker    = s["ticker"]
        sell_ts   = pd.Timestamp(s["dt"])
        prior_buys = [t for t in buy_dt_by_ticker.get(ticker, []) if t < sell_ts]
        if not prior_buys:
            orphans.append({"ticker": ticker, "sell_dt": s["dt"][:10], "raw": s.get("raw","")[:80]})

    results["orphan_sells"] = {
        "count": len(orphans),
        "examples": orphans[:10],
        "note": "Sells posted without any preceding buy alert for that ticker.",
    }

    # ── 5. rapid re-entry after loss ──────────────────────────────────────────
    if not trades_df.empty and "pnl_market_pct" in trades_df.columns:
        closed_df = trades_df[trades_df["status"] == "closed"].copy()
        closed_df["exit_dt"] = pd.to_datetime(closed_df["exit_dt"].str[:10], errors="coerce")
        closed_df = closed_df.sort_values("exit_dt").dropna(subset=["exit_dt"])

        losses = closed_df[closed_df["pnl_market_pct"] < 0][["ticker","exit_dt","pnl_market_pct"]].copy()
        re_entries = []
        for _, row in losses.iterrows():
            next_buy = next(
                (s for s in signals
                 if s["type"] == "BUY"
                 and s.get("dt")
                 and pd.Timestamp(s["dt"]) > row["exit_dt"]),
                None,
            )
            if next_buy:
                gap = (pd.Timestamp(next_buy["dt"]) - row["exit_dt"]).days
                re_entries.append(gap)

        results["re_entry_after_loss"] = {
            "loss_count":         len(losses),
            "median_days_to_next_buy": round(pd.Series(re_entries).median(), 1) if re_entries else None,
            "note": "Short gap = new picks posted quickly after losses (distraction pattern).",
        }

    return results


def print_audit(results: dict) -> None:
    sep = "=" * 70

    print(f"\n{sep}")
    print("AUDIT 1 — SELL COVERAGE")
    print(sep)
    sc = results["sell_coverage"]
    print(f"  Buy tickers ever mentioned : {sc['buy_tickers_total']}")
    print(f"  Tickers with >= 1 sell     : {sc['tickers_with_sell']}")
    print(f"  Tickers NEVER explicitly sold: {sc['tickers_never_sold']}  "
          f"({100 - sc['coverage_rate_pct']:.1f}% of all)")
    if sc["never_sold_examples"]:
        print(f"  Examples (no sell posted)  : {', '.join(sc['never_sold_examples'][:15])}")

    print(f"\n{sep}")
    print("AUDIT 2 — WINNER-ONLY BIAS")
    print(sep)
    wb = results.get("winner_only_bias", {})
    print(f"  {wb.get('closed_trades_desc','n/a')}")
    print(f"  {wb.get('open_trades_desc','n/a')}")
    cw = wb.get("closed_win_rate_pct")
    ow = wb.get("open_win_rate_pct")
    if cw is not None and ow is not None:
        delta = cw - ow
        flag = "  [FLAG: likely winner-only posting]" if delta > 20 else ""
        print(f"  Win-rate gap (closed - open): {delta:.1f}pp{flag}")
    print(f"  Note: {wb.get('note','')}")

    print(f"\n{sep}")
    print("AUDIT 3 — STATED vs ACTUAL GAINS")
    print(sep)
    sv = results.get("stated_vs_actual", {})
    print(f"  Paired samples : {sv.get('paired_samples',0)}")
    if sv.get("paired_samples", 0) > 0:
        print(f"  Mean claimed   : {sv['mean_claimed_pct']}%")
        print(f"  Mean actual    : {sv['mean_actual_pct']}%")
        ov = sv['mean_overstatement']
        flag = "  [FLAG: systematic overstatement]" if ov > 10 else ""
        print(f"  Mean overstatement: {ov}%{flag}")
    print(f"  Note: {sv.get('note','')}")
    if sv.get("all_claimed"):
        print("  Sample claimed gains in sell messages:")
        for r in sv["all_claimed"][:10]:
            act_val = r["actual"]
            import math
            if act_val is None or (isinstance(act_val, float) and math.isnan(act_val)):
                act = "  actual=n/a"
            else:
                act = f"  actual={act_val:.1f}%"
            raw_safe = r['raw'].encode("ascii", "replace").decode("ascii")
            print(f"    claimed={r['claimed']:.0f}%{act}  | {raw_safe[:60]}")

    print(f"\n{sep}")
    print("AUDIT 4 — ORPHAN SELLS (no preceding buy)")
    print(sep)
    orp = results.get("orphan_sells", {})
    print(f"  Count: {orp.get('count', 0)}")
    for ex in orp.get("examples", [])[:5]:
        print(f"    {ex['sell_dt']}  {ex['ticker']}  | {ex['raw'][:60]}")
    print(f"  Note: {orp.get('note','')}")

    print(f"\n{sep}")
    print("AUDIT 5 — RE-ENTRY SPEED AFTER LOSSES")
    print(sep)
    re = results.get("re_entry_after_loss", {})
    print(f"  Closed losing trades        : {re.get('loss_count', 'n/a')}")
    print(f"  Median days to next buy alert: {re.get('median_days_to_next_buy', 'n/a')}")
    print(f"  Note: {re.get('note','')}")


if __name__ == "__main__":
    sigs = json.loads(SIGNALS_FILE.read_text())
    df   = pd.read_csv(TRADES_FILE) if TRADES_FILE.exists() else pd.DataFrame()
    res  = run_audit(sigs, df)
    print_audit(res)

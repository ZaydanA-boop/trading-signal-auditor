"""
Market context at each signal date.

Downloads SPY, QQQ, IWM, and ^VIX then tags each date with:
  - market_regime   : bull | bear | choppy
  - spy_5d_return   : 5-day % change in SPY (momentum)
  - spy_vs_sma20    : above | below | at
  - spy_vs_sma50    : above | below | at
  - qqq_vs_sma20    : above | below | at
  - iwm_vs_sma20    : above | below | at (small cap health)
  - vix_zone        : low (<15) | medium (15-25) | high (25-35) | extreme (>35)
  - breadth_score   : 0-3 (how many of SPY/QQQ/IWM are above their 20d SMA)
"""

from __future__ import annotations
from pathlib import Path
import pandas as pd
import yfinance as yf

CONTEXT_FILE = Path(__file__).parent / "market_context.csv"
_INDICES = {"SPY": "spy", "QQQ": "qqq", "IWM": "iwm", "^VIX": "vix"}


def _sma_pos(price: float, sma: float | None, band: float = 0.005) -> str:
    if sma is None or pd.isna(sma) or sma == 0:
        return "unknown"
    r = price / sma
    if r > 1 + band:
        return "above"
    if r < 1 - band:
        return "below"
    return "at"


def fetch_market_data(start: str, force: bool = False) -> pd.DataFrame:
    if CONTEXT_FILE.exists() and not force:
        df = pd.read_csv(CONTEXT_FILE, index_col=0, parse_dates=True)
        print(f"  Market context loaded from cache ({len(df)} trading days).")
        return df

    print("  Downloading SPY, QQQ, IWM, ^VIX …")
    frames = {}
    for sym, name in _INDICES.items():
        raw = yf.download(sym, start=start, progress=False, auto_adjust=True)
        if raw.empty:
            print(f"    [WARN] {sym} returned no data")
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [c[0] for c in raw.columns]
        raw.index = pd.to_datetime(raw.index)
        frames[name] = raw["Close"].rename(name)

    ctx = pd.concat(frames.values(), axis=1).dropna(how="all")
    ctx.index = pd.to_datetime(ctx.index)

    # SMA cols
    for col in ["spy", "qqq", "iwm"]:
        if col in ctx:
            ctx[f"{col}_sma20"] = ctx[col].rolling(20).mean()
            ctx[f"{col}_sma50"] = ctx[col].rolling(50).mean()

    # SPY 5d return
    if "spy" in ctx:
        ctx["spy_5d_return"] = ctx["spy"].pct_change(5) * 100

    # Tag each row
    rows = []
    for dt, row in ctx.iterrows():
        spy_pos20 = _sma_pos(row.get("spy", float("nan")), row.get("spy_sma20"))
        spy_pos50 = _sma_pos(row.get("spy", float("nan")), row.get("spy_sma50"))
        qqq_pos20 = _sma_pos(row.get("qqq", float("nan")), row.get("qqq_sma20"))
        iwm_pos20 = _sma_pos(row.get("iwm", float("nan")), row.get("iwm_sma20"))

        breadth = sum(1 for p in [spy_pos20, qqq_pos20, iwm_pos20] if p == "above")

        if spy_pos20 == "above" and spy_pos50 == "above" and breadth >= 2:
            regime = "bull"
        elif spy_pos20 == "below" and spy_pos50 == "below":
            regime = "bear"
        else:
            regime = "choppy"

        vix = row.get("vix", float("nan"))
        if pd.isna(vix):
            vix_zone = "unknown"
        elif vix < 15:
            vix_zone = "low"
        elif vix < 25:
            vix_zone = "medium"
        elif vix < 35:
            vix_zone = "high"
        else:
            vix_zone = "extreme"

        rows.append({
            "date":          dt,
            "spy":           round(row.get("spy", float("nan")), 2),
            "qqq":           round(row.get("qqq", float("nan")), 2),
            "iwm":           round(row.get("iwm", float("nan")), 2),
            "vix":           round(vix, 2) if not pd.isna(vix) else None,
            "spy_vs_sma20":  spy_pos20,
            "spy_vs_sma50":  spy_pos50,
            "qqq_vs_sma20":  qqq_pos20,
            "iwm_vs_sma20":  iwm_pos20,
            "spy_5d_return": round(row.get("spy_5d_return", float("nan")), 2),
            "breadth_score": breadth,
            "market_regime": regime,
            "vix_zone":      vix_zone,
        })

    out = pd.DataFrame(rows).set_index("date")
    out.to_csv(CONTEXT_FILE)
    print(f"  Market context built: {len(out)} trading days -> market_context.csv")
    return out


def enrich_with_context(df: pd.DataFrame, context: pd.DataFrame) -> pd.DataFrame:
    """Left-join a DataFrame that has an entry_dt column to the market context."""
    df = df.copy()
    df["_date"] = pd.to_datetime(df["entry_dt"].str[:10])
    ctx_cols = [
        "market_regime", "vix_zone", "vix", "breadth_score",
        "spy_vs_sma20", "spy_vs_sma50", "qqq_vs_sma20", "iwm_vs_sma20",
        "spy_5d_return",
    ]
    ctx_sub = context[[c for c in ctx_cols if c in context.columns]].copy()
    ctx_sub.index = pd.to_datetime(ctx_sub.index)
    merged = df.merge(ctx_sub, left_on="_date", right_index=True, how="left")
    merged.drop(columns=["_date"], inplace=True)
    return merged


if __name__ == "__main__":
    ctx = fetch_market_data(start="2024-10-01", force=False)
    print(ctx.tail(5).to_string())

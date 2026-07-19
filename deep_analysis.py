"""
Deep quantitative analysis of trading signals.

Core innovation: uses UNBIASED 30-day forward returns (market prices) for
every buy signal instead of FIFO-matched closed trades.  This eliminates
winner-only bias from the evaluation sample.

Produces:
  enriched_trades.csv  - every buy signal + 30d outcome + all conditions
  deep_analysis.txt    - full findings report
"""

from __future__ import annotations
import sys
import json
import re
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np

ROOT = Path(__file__).parent

# Force UTF-8 on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── Sector / theme classification ────────────────────────────────────────────
SECTOR_MAP: dict[str, str] = {
    # Quantum computing
    **{t: "quantum" for t in [
        "QBTS","RGTI","IONQ","QUBT","QTUM","ARQQ","QMCO","IBM","MSFT",
    ]},
    # AI / big tech
    **{t: "ai_tech" for t in [
        "BBAI","SOUN","PLTR","NVDA","MSFT","GOOG","GOOGL","META","AMZN",
        "AAPL","AMD","SMCI","RXRX","LAES","RKLB","LUNR","ACHR",
    ]},
    # Biotech / pharma
    **{t: "biotech" for t in [
        "ATAI","MNMD","SAVA","BFLY","RXRX","MNDR","AVXL","BCRX",
        "XOMA","ABEO","ABVC","FGEN","VTYX","QURE","GILD","MRNA",
        "IBIO","BRTX","IMUX","ZENA","ONVO","SOBR","REBN","CNSP","MGOL",
    ]},
    # EV / clean energy
    **{t: "ev_energy" for t in [
        "NKLA","FFIE","TSLA","TSLL","RIVN","LCID","NIO","CHPT","BLNK",
        "MVST","AMPX","FCEL","PLUG","BE","BLDP","AMTX",
    ]},
    # Small-cap momentum / misc
    **{t: "momentum" for t in [
        "KULR","GRRR","TSSI","HIMX","APPS","SENS","SMCI","BBAI",
        "CPIX","USAU","CFLT","NKLA","XNET","REBN","CLOV","KLTR",
        "MVIS","VNET","API","WIMI","RPID","LAES","WMI","RILY",
        "JVA","GOTU","OPK","IBIO","NBY","BRTX","FGEN","SOBR",
        "APLD","LCTX","IBIO","BFLY","MNDR","EQ","ATAI",
    ]},
}

QUANTUM_TICKERS = {"QBTS","RGTI","IONQ","QUBT","QTUM","ARQQ"}
SMALLCAP_PREFIX = set()


def classify_sector(ticker: str) -> str:
    return SECTOR_MAP.get(ticker.upper(), "other")


# ── Load helpers ─────────────────────────────────────────────────────────────

def load_prices() -> dict[str, pd.DataFrame]:
    prices = {}
    for f in (ROOT / "prices").glob("*.csv"):
        try:
            df = pd.read_csv(f, index_col=0, parse_dates=True)
            if not df.empty:
                prices[f.stem] = df
        except Exception:
            pass
    return prices


def forward_return(ticker: str, entry_date: str, days: int,
                   prices: dict[str, pd.DataFrame]) -> float | None:
    """Return from close on entry_date to close ~`days` calendar days later."""
    df = prices.get(ticker)
    if df is None or df.empty:
        return None
    ts = pd.Timestamp(entry_date[:10])
    subset = df[df.index >= ts]
    if len(subset) < 2:
        return None
    entry_close = float(subset.iloc[0]["Close"])

    # Find row closest to ts + days
    target = ts + pd.Timedelta(days=days)
    future = df[df.index >= target]
    if future.empty:
        # Use last available if target is in the future
        exit_close = float(df.iloc[-1]["Close"])
    else:
        exit_close = float(future.iloc[0]["Close"])

    if entry_close == 0:
        return None
    return (exit_close / entry_close - 1) * 100


# ── Build enriched dataset ────────────────────────────────────────────────────

def build_enriched(prices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    signals_file = ROOT / "signals_parsed.json"
    tech_file    = ROOT / "technicals.csv"
    ctx_file     = ROOT / "market_context.csv"

    signals = json.loads(signals_file.read_text())
    buys    = [s for s in signals if s["type"] == "BUY" and s.get("ticker") and s.get("dt")]

    tech_df = pd.read_csv(tech_file) if tech_file.exists() else pd.DataFrame()
    ctx_df  = pd.read_csv(ctx_file, index_col=0, parse_dates=True) if ctx_file.exists() else pd.DataFrame()

    # tech lookup: (ticker, date) -> row
    tech_lookup: dict[tuple, dict] = {}
    if not tech_df.empty:
        for _, row in tech_df.iterrows():
            key = (str(row.get("ticker", "")), str(row.get("signal_dt", ""))[:10])
            tech_lookup[key] = row.to_dict()

    rows = []
    for s in buys:
        ticker   = s["ticker"]
        entry_dt = s["dt"]
        date_key = entry_dt[:10]

        tech = tech_lookup.get((ticker, date_key), {})

        # Forward returns
        r1  = forward_return(ticker, entry_dt, 1,  prices)
        r3  = forward_return(ticker, entry_dt, 3,  prices)
        r7  = forward_return(ticker, entry_dt, 7,  prices)
        r14 = forward_return(ticker, entry_dt, 14, prices)
        r30 = forward_return(ticker, entry_dt, 30, prices)

        # Market context
        ctx_row = {}
        if not ctx_df.empty:
            ts = pd.Timestamp(date_key)
            sub = ctx_df[ctx_df.index <= ts]
            if not sub.empty:
                ctx_row = sub.iloc[-1].to_dict()

        # Same-day signal count (density)
        # (filled after we have all rows)

        row = {
            "ticker":       ticker,
            "entry_dt":     entry_dt,
            "entry_date":   date_key,
            "entry_stated": s["price"],
            "sector":       classify_sector(ticker),
            "target_low":   s.get("target_low"),
            "target_high":  s.get("target_high"),
            # Technical conditions
            "rsi14":        tech.get("rsi14"),
            "rsi_zone":     tech.get("rsi_zone","unknown"),
            "vs_sma20":     tech.get("vs_sma20","unknown"),
            "vs_sma50":     tech.get("vs_sma50","unknown"),
            "vol_zone":     tech.get("vol_zone","unknown"),
            "bb_zone":      tech.get("bb_zone","unknown"),
            "vol_ratio":    tech.get("vol_ratio"),
            # Market context
            "market_regime":  ctx_row.get("market_regime","unknown"),
            "vix_zone":       ctx_row.get("vix_zone","unknown"),
            "vix":            ctx_row.get("vix"),
            "breadth_score":  ctx_row.get("breadth_score"),
            "spy_5d_return":  ctx_row.get("spy_5d_return"),
            "iwm_vs_sma20":   ctx_row.get("iwm_vs_sma20","unknown"),
            # Outcomes (unbiased 30d window)
            "ret_1d":  r1,
            "ret_3d":  r3,
            "ret_7d":  r7,
            "ret_14d": r14,
            "ret_30d": r30,
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    # Signal density: number of buy alerts on the same date
    density = df.groupby("entry_date")["ticker"].count().rename("signals_same_day")
    df = df.join(density, on="entry_date")

    return df


# ── Analysis helpers ──────────────────────────────────────────────────────────

def win_rate_table(df: pd.DataFrame, group_col: str, ret_col: str = "ret_30d") -> pd.DataFrame:
    valid = df.dropna(subset=[ret_col])
    result = []
    for val, grp in valid.groupby(group_col):
        returns = grp[ret_col]
        result.append({
            group_col:    val,
            "n":          len(returns),
            "win_rate":   round(100 * (returns > 0).mean(), 1),
            "mean_ret":   round(returns.mean(), 1),
            "median_ret": round(returns.median(), 1),
            "sharpe":     round(returns.mean() / returns.std(), 2) if returns.std() > 0 else None,
        })
    return pd.DataFrame(result).sort_values("mean_ret", ascending=False)


def portfolio_metrics(returns: pd.Series, label: str) -> dict:
    r = returns.dropna()
    if r.empty:
        return {"label": label}

    # Treat each trade as an independent bet (equal weight)
    win_rate   = (r > 0).mean()
    avg_win    = r[r > 0].mean() if (r > 0).any() else 0.0
    avg_loss   = r[r < 0].mean() if (r < 0).any() else 0.0
    profit_factor = abs(avg_win * win_rate / (avg_loss * (1 - win_rate))) if avg_loss != 0 else float("inf")

    # Kelly fraction (simplified)
    if avg_loss != 0:
        b = avg_win / abs(avg_loss)
        kelly = (b * win_rate - (1 - win_rate)) / b
    else:
        kelly = win_rate

    # Approximate cumulative return if equal-weighting all signals
    cum_ret = (1 + r / 100).prod() - 1

    # Annualised Sharpe (daily vol proxy: std / sqrt(252/30))
    ann_factor = np.sqrt(252 / 30)
    sharpe = (r.mean() / r.std()) * ann_factor if r.std() > 0 else None

    # Max drawdown (on cumulative equity curve)
    equity = (1 + r / 100).cumprod()
    roll_max = equity.cummax()
    dd = (equity - roll_max) / roll_max
    max_dd = dd.min() * 100

    return {
        "label":          label,
        "n":              len(r),
        "win_rate":       round(win_rate * 100, 1),
        "avg_win":        round(avg_win, 1),
        "avg_loss":       round(avg_loss, 1),
        "profit_factor":  round(profit_factor, 2),
        "kelly_pct":      round(max(kelly, 0) * 100, 1),
        "cum_return_pct": round(cum_ret * 100, 1),
        "ann_sharpe":     round(sharpe, 2) if sharpe else None,
        "max_dd_pct":     round(max_dd, 1),
        "mean_ret":       round(r.mean(), 1),
        "median_ret":     round(r.median(), 1),
        "std_ret":        round(r.std(), 1),
    }


def hold_time_profile(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, label in [("ret_1d","1 day"),("ret_3d","3 days"),
                        ("ret_7d","7 days"),("ret_14d","14 days"),("ret_30d","30 days")]:
        r = df[col].dropna()
        if r.empty:
            continue
        rows.append({
            "hold_period":  label,
            "n":            len(r),
            "win_rate_pct": round(100*(r>0).mean(),1),
            "mean_ret_pct": round(r.mean(),1),
            "med_ret_pct":  round(r.median(),1),
            "pct_gt_5":     round(100*(r>5).mean(),1),
            "pct_lt_neg5":  round(100*(r<-5).mean(),1),
        })
    return pd.DataFrame(rows)


def sector_breakdown(df: pd.DataFrame, ret_col: str = "ret_30d") -> pd.DataFrame:
    return win_rate_table(df, "sector", ret_col)


def regime_breakdown(df: pd.DataFrame, ret_col: str = "ret_30d") -> pd.DataFrame:
    return win_rate_table(df, "market_regime", ret_col)


def density_effect(df: pd.DataFrame, ret_col: str = "ret_30d") -> pd.DataFrame:
    valid = df.dropna(subset=[ret_col]).copy()
    valid["density_bucket"] = pd.cut(
        valid["signals_same_day"],
        bins=[0, 1, 3, 6, 100],
        labels=["1 signal", "2-3 signals", "4-6 signals", "7+ signals"],
    )
    return win_rate_table(valid, "density_bucket", ret_col)


def time_of_day_effect(df: pd.DataFrame, ret_col: str = "ret_30d") -> pd.DataFrame:
    valid = df.dropna(subset=[ret_col]).copy()
    valid["hour"] = pd.to_datetime(valid["entry_dt"]).dt.hour
    valid["session"] = pd.cut(
        valid["hour"],
        bins=[0, 9, 10, 12, 14, 24],
        labels=["pre-market(<9:30)","open(9:30-10)","mid-morning(10-12)","afternoon(12-14)","late(14+)"],
    )
    return win_rate_table(valid, "session", ret_col)


def condition_correlation(df: pd.DataFrame, ret_col: str = "ret_30d") -> pd.DataFrame:
    """Win rate by RSI zone, volume zone, SMA position, BB zone, market regime."""
    rows = []
    valid = df.dropna(subset=[ret_col])
    conditions = {
        "rsi_zone":      ["oversold","neutral","overbought"],
        "vs_sma20":      ["above","below","at"],
        "vs_sma50":      ["above","below","at"],
        "vol_zone":      ["spike","elevated","normal"],
        "bb_zone":       ["at_lower","mid","at_upper"],
        "market_regime": ["bull","choppy","bear"],
        "vix_zone":      ["low","medium","high","extreme"],
        "iwm_vs_sma20":  ["above","below"],
    }
    for col, vals in conditions.items():
        for val in vals:
            mask = valid[col] == val
            grp  = valid.loc[mask, ret_col]
            if len(grp) < 5:
                continue
            rows.append({
                "condition":  f"{col}={val}",
                "n":          len(grp),
                "win_rate":   round(100*(grp>0).mean(),1),
                "mean_ret":   round(grp.mean(),1),
                "median_ret": round(grp.median(),1),
                "edge":       round(grp.mean() - valid[ret_col].mean(), 1),
            })
    return pd.DataFrame(rows).sort_values("edge", ascending=False)


def quantum_vs_non(df: pd.DataFrame, ret_col: str = "ret_30d") -> pd.DataFrame:
    valid = df.dropna(subset=[ret_col]).copy()
    valid["is_quantum"] = valid["ticker"].isin(QUANTUM_TICKERS)
    return win_rate_table(valid, "is_quantum", ret_col)


def streak_analysis(df: pd.DataFrame, ret_col: str = "ret_30d") -> dict:
    """Consecutive win/loss streaks in chronological order."""
    ordered = df.sort_values("entry_dt").dropna(subset=[ret_col])
    wins  = (ordered[ret_col] > 0).astype(int).tolist()
    max_win  = max_streak(wins, 1)
    max_loss = max_streak(wins, 0)
    return {"max_consecutive_wins": max_win, "max_consecutive_losses": max_loss}


def max_streak(seq: list[int], target: int) -> int:
    best = cur = 0
    for v in seq:
        cur = cur + 1 if v == target else 0
        best = max(best, cur)
    return best


def vix_corr(df: pd.DataFrame, ret_col: str = "ret_30d") -> float | None:
    valid = df.dropna(subset=[ret_col, "vix"])
    if len(valid) < 10:
        return None
    return round(valid[["vix", ret_col]].corr().iloc[0, 1], 3)


def spy_momentum_corr(df: pd.DataFrame, ret_col: str = "ret_30d") -> float | None:
    valid = df.dropna(subset=[ret_col, "spy_5d_return"])
    if len(valid) < 10:
        return None
    return round(valid[["spy_5d_return", ret_col]].corr().iloc[0, 1], 3)


# ── Print helpers ─────────────────────────────────────────────────────────────

def sep(title: str = "") -> None:
    print()
    print("=" * 70)
    if title:
        print(title)
        print("=" * 70)


def print_metrics(m: dict) -> None:
    print(f"  n={m['n']}  win%={m['win_rate']}%  mean={m['mean_ret']}%  "
          f"median={m['median_ret']}%")
    print(f"  avg_win={m['avg_win']}%  avg_loss={m['avg_loss']}%  "
          f"profit_factor={m['profit_factor']}")
    print(f"  Kelly={m['kelly_pct']}%  cumulative_return={m['cum_return_pct']}%")
    print(f"  Ann.Sharpe={m['ann_sharpe']}  MaxDrawdown={m['max_dd_pct']}%")


def print_table(df: pd.DataFrame) -> None:
    if df.empty:
        print("  (no data)")
        return
    print("  " + df.to_string(index=False).replace("\n", "\n  "))


# ── Main ──────────────────────────────────────────────────────────────────────

def run() -> pd.DataFrame:
    from market_context import fetch_market_data

    print("Loading prices …")
    prices = load_prices()
    print(f"  {len(prices)} tickers cached")

    print("Fetching market context …")
    ctx = fetch_market_data(start="2024-10-01")

    print("Building enriched dataset …")
    df = build_enriched(prices)
    df.to_csv(ROOT / "enriched_trades.csv", index=False)
    print(f"  {len(df)} buy signals enriched -> enriched_trades.csv")

    # ── 1. Overall unbiased performance ──────────────────────────────────────
    sep("1. OVERALL UNBIASED 30-DAY PERFORMANCE (all buy signals, n=" + str(df["ret_30d"].notna().sum()) + ")")
    m_all = portfolio_metrics(df["ret_30d"], "All signals")
    print_metrics(m_all)

    sep("2. HOLD-TIME PROFILE")
    print_table(hold_time_profile(df))

    sep("3. CONDITION CORRELATION WITH 30D RETURN")
    print("  (edge = this condition's mean return minus overall mean)")
    print_table(condition_correlation(df))

    sep("4. WIN RATE BY SECTOR / THEME")
    print_table(sector_breakdown(df))

    sep("5. WIN RATE BY MARKET REGIME")
    print_table(regime_breakdown(df))

    sep("6. SIGNAL DENSITY EFFECT")
    print("  (Does over-alerting on a single day hurt performance?)")
    print_table(density_effect(df))

    sep("7. TIME-OF-DAY EFFECT")
    print_table(time_of_day_effect(df))

    sep("8. QUANTUM COMPUTING vs ALL OTHER SECTORS")
    print_table(quantum_vs_non(df))

    sep("9. STREAK ANALYSIS")
    st = streak_analysis(df)
    print(f"  Max consecutive wins : {st['max_consecutive_wins']}")
    print(f"  Max consecutive losses: {st['max_consecutive_losses']}")

    sep("10. MACRO CORRELATIONS")
    print(f"  Corr(VIX, 30d return)         : {vix_corr(df)}")
    print(f"  Corr(SPY 5d momentum, 30d ret): {spy_momentum_corr(df)}")

    sep("11. BULL vs BEAR vs CHOPPY DEEP DIVE")
    for regime in ["bull", "choppy", "bear"]:
        sub = df[df["market_regime"] == regime]["ret_30d"]
        if sub.notna().sum() < 5:
            continue
        m = portfolio_metrics(sub, regime)
        print(f"  [{regime.upper():7s}] win%={m['win_rate']}%  mean={m['mean_ret']}%  "
              f"Kelly={m['kelly_pct']}%  Sharpe={m['ann_sharpe']}")

    sep("12. VIX ZONE DEEP DIVE")
    for zone in ["low","medium","high","extreme"]:
        sub = df[df["vix_zone"] == zone]["ret_30d"]
        if sub.notna().sum() < 5:
            continue
        m = portfolio_metrics(sub, zone)
        print(f"  [VIX={zone:7s}] n={m['n']}  win%={m['win_rate']}%  "
              f"mean={m['mean_ret']}%  Sharpe={m['ann_sharpe']}")

    sep("13. SMALL-CAP HEALTH (IWM vs SMA20) EFFECT")
    for pos in ["above","below"]:
        sub = df[df["iwm_vs_sma20"] == pos]["ret_30d"]
        if sub.notna().sum() < 5:
            continue
        m = portfolio_metrics(sub, f"IWM {pos} SMA20")
        print(f"  [IWM {pos:5s} SMA20] win%={m['win_rate']}%  mean={m['mean_ret']}%")

    sep("14. SURVIVORSHIP / DELISTED TICKERS")
    delisted_in_signals = [
        s for s in json.loads((ROOT/"signals_parsed.json").read_text())
        if s["type"]=="BUY" and s.get("ticker") and s["ticker"] not in prices
    ]
    dl_tickers = sorted({s["ticker"] for s in delisted_in_signals})
    print(f"  Buy signals for tickers with no price data: {len(delisted_in_signals)}")
    print(f"  Tickers: {dl_tickers}")
    print(f"  NOTE: If these are mostly failures/delistings, true P&L is WORSE than computed.")

    sep("PIPELINE COMPLETE")
    print(f"  enriched_trades.csv saved ({len(df)} rows)")
    return df


if __name__ == "__main__":
    run()

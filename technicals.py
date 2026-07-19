"""
Step 4b — Technical conditions at each buy-signal entry date.

For every buy signal, using the 60 days of OHLCV before (and including) the
signal date, compute:
  - RSI(14) at signal date
  - Close vs SMA(20) and SMA(50): above / below / at (within 1%)
  - Volume vs 20d avg volume: spike (>2x), elevated (1.5–2x), normal
  - Price vs Bollinger Bands (20, 2σ): upper / mid / lower

Outputs:
  - technicals.csv: one row per buy signal with all indicator values
  - A summary table of how often each condition held at entry
"""

from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import ta

SIGNALS_FILE    = Path(__file__).parent / "signals_parsed.json"
TECHNICALS_FILE = Path(__file__).parent / "technicals.csv"

RSI_PERIOD    = 14
SMA_SHORT     = 20
SMA_LONG      = 50
VOL_WINDOW    = 20
BB_WINDOW     = 20
BB_STD        = 2


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add indicator columns to a price DataFrame in place."""
    close  = df["Close"].astype(float)
    volume = df.get("Volume", pd.Series(dtype=float)).astype(float)

    df["rsi14"]      = ta.momentum.RSIIndicator(close, window=RSI_PERIOD).rsi()
    df["sma20"]      = close.rolling(SMA_SHORT).mean()
    df["sma50"]      = close.rolling(SMA_LONG).mean()
    df["vol_avg20"]  = volume.rolling(VOL_WINDOW).mean()
    df["vol_ratio"]  = volume / df["vol_avg20"]

    bb = ta.volatility.BollingerBands(close, window=BB_WINDOW, window_dev=BB_STD)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_mid"]   = bb.bollinger_mavg()
    return df


def classify_rsi(rsi: float | None) -> str:
    if rsi is None or pd.isna(rsi):
        return "unknown"
    if rsi < 30:
        return "oversold"
    if rsi > 70:
        return "overbought"
    return "neutral"


def classify_sma(price: float, sma: float | None, pct_band: float = 0.01) -> str:
    if sma is None or pd.isna(sma) or sma == 0:
        return "unknown"
    ratio = price / sma
    if ratio < (1 - pct_band):
        return "below"
    if ratio > (1 + pct_band):
        return "above"
    return "at"


def classify_volume(vol_ratio: float | None) -> str:
    if vol_ratio is None or pd.isna(vol_ratio):
        return "unknown"
    if vol_ratio >= 2.0:
        return "spike"
    if vol_ratio >= 1.5:
        return "elevated"
    return "normal"


def classify_bb(price: float, upper: float | None, lower: float | None) -> str:
    if upper is None or lower is None or pd.isna(upper) or pd.isna(lower):
        return "unknown"
    if price >= upper:
        return "at_upper"
    if price <= lower:
        return "at_lower"
    return "mid"


def tag_entry(
    ticker: str,
    signal_dt: str,
    stated_price: float,
    prices: dict[str, pd.DataFrame],
) -> dict:
    base = {
        "ticker":        ticker,
        "signal_dt":     signal_dt[:10],
        "entry_stated":  stated_price,
        "rsi14":         None,
        "rsi_zone":      "unknown",
        "sma20":         None,
        "vs_sma20":      "unknown",
        "sma50":         None,
        "vs_sma50":      "unknown",
        "vol_ratio":     None,
        "vol_zone":      "unknown",
        "bb_zone":       "unknown",
        "market_open":   None,
    }

    df = prices.get(ticker)
    if df is None or df.empty:
        return base

    df = compute_indicators(df.copy())
    sig_ts = pd.Timestamp(signal_dt[:10])

    # Find the trading day on or just before the signal date
    subset = df[df.index <= sig_ts]
    if subset.empty:
        return base

    row   = subset.iloc[-1]
    close = float(row["Close"])

    base.update({
        "rsi14":       round(float(row["rsi14"]), 1) if not pd.isna(row["rsi14"]) else None,
        "rsi_zone":    classify_rsi(row["rsi14"]),
        "sma20":       round(float(row["sma20"]), 3) if not pd.isna(row["sma20"]) else None,
        "vs_sma20":    classify_sma(close, row["sma20"]),
        "sma50":       round(float(row["sma50"]), 3) if not pd.isna(row["sma50"]) else None,
        "vs_sma50":    classify_sma(close, row["sma50"]),
        "vol_ratio":   round(float(row["vol_ratio"]), 2) if not pd.isna(row["vol_ratio"]) else None,
        "vol_zone":    classify_volume(row["vol_ratio"]),
        "bb_zone":     classify_bb(close, row["bb_upper"], row["bb_lower"]),
        "market_open": round(float(df[df.index >= sig_ts].iloc[0]["Open"]), 4)
                       if not df[df.index >= sig_ts].empty else None,
    })
    return base


def run_technicals(signals: list[dict], prices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for s in signals:
        if s["type"] != "BUY" or not s.get("ticker") or not s.get("dt"):
            continue
        row = tag_entry(s["ticker"], s["dt"], s["price"], prices)
        rows.append(row)
    return pd.DataFrame(rows)


def print_summary(df: pd.DataFrame) -> None:
    if df.empty:
        print("  No technical data computed.")
        return

    sep = "=" * 70
    print(f"\n{sep}")
    print("TECHNICALS SUMMARY — conditions at buy-signal entry")
    print(sep)
    n = len(df)

    def pct(series, val):
        return f"{100 * (series == val).sum() / n:.0f}%  ({(series == val).sum()}/{n})"

    print(f"\n  RSI(14) at entry:")
    print(f"    Oversold  (<30) : {pct(df['rsi_zone'], 'oversold')}")
    print(f"    Neutral (30-70) : {pct(df['rsi_zone'], 'neutral')}")
    print(f"    Overbought (>70): {pct(df['rsi_zone'], 'overbought')}")
    print(f"    Unknown         : {pct(df['rsi_zone'], 'unknown')}")

    print(f"\n  Price vs SMA(20):")
    print(f"    Above SMA20 : {pct(df['vs_sma20'], 'above')}")
    print(f"    Below SMA20 : {pct(df['vs_sma20'], 'below')}")
    print(f"    At SMA20    : {pct(df['vs_sma20'], 'at')}")

    print(f"\n  Price vs SMA(50):")
    print(f"    Above SMA50 : {pct(df['vs_sma50'], 'above')}")
    print(f"    Below SMA50 : {pct(df['vs_sma50'], 'below')}")
    print(f"    At SMA50    : {pct(df['vs_sma50'], 'at')}")

    print(f"\n  Volume at entry:")
    print(f"    Spike (>2x avg)    : {pct(df['vol_zone'], 'spike')}")
    print(f"    Elevated (1.5-2x)  : {pct(df['vol_zone'], 'elevated')}")
    print(f"    Normal (<1.5x)     : {pct(df['vol_zone'], 'normal')}")

    print(f"\n  Bollinger Band position:")
    print(f"    At upper band : {pct(df['bb_zone'], 'at_upper')}")
    print(f"    Mid band      : {pct(df['bb_zone'], 'mid')}")
    print(f"    At lower band : {pct(df['bb_zone'], 'at_lower')}")

    # Stated entry vs next-day open slippage
    valid = df.dropna(subset=["entry_stated", "market_open"])
    if not valid.empty:
        valid = valid.copy()
        valid["slippage_pct"] = (valid["market_open"] / valid["entry_stated"] - 1) * 100
        print(f"\n  Entry-price slippage (stated vs next-day open):")
        print(f"    n={len(valid)}  "
              f"mean={valid['slippage_pct'].mean():.1f}%  "
              f"median={valid['slippage_pct'].median():.1f}%")
        print(f"    (Positive = market already above operator's stated price at open)")


if __name__ == "__main__":
    from fetch_prices import load_cached
    sigs   = json.loads(SIGNALS_FILE.read_text())
    prices = load_cached()
    df     = run_technicals(sigs, prices)
    df.to_csv(TECHNICALS_FILE, index=False)
    print_summary(df)
    print(f"\nSaved -> {TECHNICALS_FILE}")

"""
Step 2 — download daily OHLCV from yfinance for every ticker in signals_parsed.json.
Results cached to prices/<TICKER>.csv to avoid re-fetching.
"""

import json
import time
from pathlib import Path
import pandas as pd
import yfinance as yf

SIGNALS_FILE = Path(__file__).parent / "signals_parsed.json"
PRICES_DIR   = Path(__file__).parent / "prices"
PRICES_DIR.mkdir(exist_ok=True)

# Pull from 90 days before the earliest signal to get enough history for indicators
LOOKBACK_DAYS = 90


def earliest_signal_date(signals: list[dict]) -> str:
    dates = [s["dt"][:10] for s in signals if s.get("dt")]
    return min(dates) if dates else "2025-01-01"


def load_tickers(signals: list[dict]) -> list[str]:
    return sorted({
        s["ticker"]
        for s in signals
        if s.get("ticker") and s["type"] == "BUY"
    })


def fetch_ticker(ticker: str, start: str, end: str = None) -> pd.DataFrame | None:
    cache = PRICES_DIR / f"{ticker}.csv"
    if cache.exists():
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        # Refresh if cache is older than today
        if not df.empty:
            return df

    try:
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        if df.empty:
            print(f"  [WARN] {ticker}: no data returned")
            return None
        # Flatten MultiIndex columns yfinance sometimes returns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        df.index = pd.to_datetime(df.index)
        df.to_csv(cache)
        return df
    except Exception as e:
        print(f"  [ERROR] {ticker}: {e}")
        return None


def fetch_all(signals: list[dict], force: bool = False) -> dict[str, pd.DataFrame]:
    if force:
        for f in PRICES_DIR.glob("*.csv"):
            f.unlink()

    tickers = load_tickers(signals)
    start_date_raw = earliest_signal_date(signals)
    # Subtract lookback for indicator warmup
    start_dt = pd.Timestamp(start_date_raw) - pd.Timedelta(days=LOOKBACK_DAYS)
    start = start_dt.strftime("%Y-%m-%d")

    print(f"Fetching prices for {len(tickers)} tickers (start={start}) ...")
    prices = {}
    failed = []
    for i, ticker in enumerate(tickers, 1):
        df = fetch_ticker(ticker, start=start)
        if df is not None and not df.empty:
            prices[ticker] = df
        else:
            failed.append(ticker)
        if i % 20 == 0:
            print(f"  {i}/{len(tickers)} done …")
            time.sleep(0.5)

    print(f"  Fetched: {len(prices)}  Failed: {len(failed)}")
    if failed:
        print(f"  Failed tickers: {failed}")
    return prices


def load_cached() -> dict[str, pd.DataFrame]:
    prices = {}
    for f in PRICES_DIR.glob("*.csv"):
        try:
            df = pd.read_csv(f, index_col=0, parse_dates=True)
            if not df.empty:
                prices[f.stem] = df
        except Exception:
            pass
    return prices


if __name__ == "__main__":
    sigs = json.loads(SIGNALS_FILE.read_text())
    fetch_all(sigs, force=False)
    print("Done.")

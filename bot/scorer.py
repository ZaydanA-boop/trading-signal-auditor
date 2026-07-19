"""
Signal scorer — applies the learned weights from signal_filter.py to live signals.

For each incoming BUY signal:
  1. Fetches current market context (SPY/QQQ regime, VIX).
  2. Computes technical indicators (RSI, SMA, BB, volume) from fresh yfinance data.
  3. Applies the additive weight table -> score.
  4. Returns score + feature dict for logging.
"""

from __future__ import annotations
import sys
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf
import ta

sys.path.insert(0, str(Path(__file__).parent.parent))
from bot.config import SCORE_WEIGHTS_FILE, MIN_SCORE_THRESHOLD, EARNINGS_BUFFER_DAYS
from bot.signal_monitor import Signal

log = logging.getLogger(__name__)

# Cache market context for 5 minutes to avoid hammering yfinance
_ctx_cache: dict = {}
_ctx_ts: datetime | None = None
CTX_TTL_SECS = 300


def _fetch_ctx() -> dict:
    global _ctx_cache, _ctx_ts
    now = datetime.utcnow()
    if _ctx_ts and (now - _ctx_ts).seconds < CTX_TTL_SECS:
        return _ctx_cache

    ctx: dict = {}
    for sym, name in [("SPY","spy"),("QQQ","qqq"),("IWM","iwm"),("^VIX","vix")]:
        try:
            df = yf.download(sym, period="60d", progress=False, auto_adjust=True)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [c[0] for c in df.columns]
            close = df["Close"].astype(float)
            sma20 = close.rolling(20).mean().iloc[-1]
            sma50 = close.rolling(50).mean().iloc[-1]
            last  = float(close.iloc[-1])
            ctx[name]           = last
            ctx[f"{name}_sma20"] = float(sma20)
            ctx[f"{name}_sma50"] = float(sma50)
        except Exception as e:
            log.warning(f"ctx fetch {sym}: {e}")

    spy  = ctx.get("spy", 0)
    s20  = ctx.get("spy_sma20", 0)
    s50  = ctx.get("spy_sma50", 0)
    qqq  = ctx.get("qqq", 0)
    q20  = ctx.get("qqq_sma20", 0)
    iwm  = ctx.get("iwm", 0)
    i20  = ctx.get("iwm_sma20", 0)

    def pos(p, s, band=0.005):
        if not s: return "unknown"
        r = p/s if s else 0
        return "above" if r > 1+band else ("below" if r < 1-band else "at")

    spy_pos20 = pos(spy, s20)
    spy_pos50 = pos(spy, s50)
    qqq_pos20 = pos(qqq, q20)
    iwm_pos20 = pos(iwm, i20)
    breadth   = sum(1 for p in [spy_pos20, qqq_pos20, iwm_pos20] if p == "above")

    ctx["spy_vs_sma20"] = spy_pos20
    ctx["spy_vs_sma50"] = spy_pos50
    ctx["qqq_vs_sma20"] = qqq_pos20
    ctx["iwm_vs_sma20"] = iwm_pos20
    ctx["breadth_score"] = breadth

    if spy_pos20 == "above" and spy_pos50 == "above" and breadth >= 2:
        ctx["market_regime"] = "bull"
    elif spy_pos20 == "below" and spy_pos50 == "below":
        ctx["market_regime"] = "bear"
    else:
        ctx["market_regime"] = "choppy"

    v = ctx.get("vix", 20)
    ctx["vix_zone"] = "low" if v < 15 else ("medium" if v < 25 else ("high" if v < 35 else "extreme"))

    _ctx_cache = ctx
    _ctx_ts    = now
    return ctx


def _fetch_technicals(ticker: str) -> dict:
    try:
        df = yf.download(ticker, period="200d", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        if df.empty:
            return {}

        close  = df["Close"].astype(float)
        volume = df.get("Volume", pd.Series(dtype=float)).astype(float)

        rsi    = ta.momentum.RSIIndicator(close, window=14).rsi().iloc[-1]
        sma20  = close.rolling(20).mean().iloc[-1]
        sma50  = close.rolling(50).mean().iloc[-1]
        avg_vol= volume.rolling(20).mean().iloc[-1]
        last_v = float(volume.iloc[-1])
        last_c = float(close.iloc[-1])
        vol_r  = last_v / avg_vol if avg_vol > 0 else 1.0

        bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
        bb_up  = float(bb.bollinger_hband().iloc[-1])
        bb_lo  = float(bb.bollinger_lband().iloc[-1])

        def sma_pos(p, s, band=0.01):
            if not s: return "unknown"
            r = p/s
            return "above" if r > 1+band else ("below" if r < 1-band else "at")

        return {
            "rsi14":    round(float(rsi), 1),
            "rsi_zone": "oversold" if rsi < 30 else ("overbought" if rsi > 70 else "neutral"),
            "vs_sma20": sma_pos(last_c, float(sma20)),
            "vs_sma50": sma_pos(last_c, float(sma50)),
            "vol_ratio": round(vol_r, 2),
            "vol_zone": "spike" if vol_r >= 2 else ("elevated" if vol_r >= 1.5 else "normal"),
            "bb_zone":  "at_upper" if last_c >= bb_up else ("at_lower" if last_c <= bb_lo else "mid"),
            "avg_volume": int(avg_vol),
        }
    except Exception as e:
        log.warning(f"technicals {ticker}: {e}")
        return {}


def _near_earnings(ticker: str) -> tuple[bool, str]:
    """Return (True, date_str) if earnings are within EARNINGS_BUFFER_DAYS, else (False, '')."""
    try:
        cal = yf.Ticker(ticker).calendar
        if cal is None:
            return False, ""
        # yfinance returns dict with 'Earnings Date' key (list of Timestamps)
        dates = cal.get("Earnings Date", [])
        if not dates:
            return False, ""
        if not hasattr(dates, "__iter__") or isinstance(dates, str):
            dates = [dates]
        today = pd.Timestamp.now(tz="UTC").normalize()
        buffer = pd.Timedelta(days=EARNINGS_BUFFER_DAYS)
        for d in dates:
            d = pd.Timestamp(d)
            if not d.tzinfo:
                d = d.tz_localize("UTC")
            if abs((d - today).days) <= EARNINGS_BUFFER_DAYS:
                return True, d.strftime("%Y-%m-%d")
        return False, ""
    except Exception as e:
        log.debug(f"earnings check {ticker}: {e}")
        return False, ""   # fail open — don't block trade on API error


def load_weights() -> dict:
    if not SCORE_WEIGHTS_FILE.exists():
        log.warning("score_weights.json not found; all scores will be 0.")
        return {"weights": {}, "meta": {"optimal_threshold": MIN_SCORE_THRESHOLD}}
    return json.loads(SCORE_WEIGHTS_FILE.read_text())


class Scorer:
    def __init__(self):
        self.weights = load_weights()
        self.threshold = self.weights.get("meta", {}).get("optimal_threshold", MIN_SCORE_THRESHOLD)
        log.info(f"Scorer loaded. Min threshold={self.threshold}")

    def evaluate(self, sig: Signal) -> tuple[float, dict]:
        """Return (score, features) for a BUY signal."""
        ctx  = _fetch_ctx()
        tech = _fetch_technicals(sig.ticker) if sig.ticker else {}

        features = {
            "rsi_zone":      tech.get("rsi_zone", "unknown"),
            "vs_sma20":      tech.get("vs_sma20", "unknown"),
            "vs_sma50":      tech.get("vs_sma50", "unknown"),
            "vol_zone":      tech.get("vol_zone", "unknown"),
            "bb_zone":       tech.get("bb_zone", "unknown"),
            "market_regime": ctx.get("market_regime", "unknown"),
            "vix_zone":      ctx.get("vix_zone", "unknown"),
            "iwm_vs_sma20":  ctx.get("iwm_vs_sma20", "unknown"),
            # Raw values for logging
            "rsi14":         tech.get("rsi14"),
            "vol_ratio":     tech.get("vol_ratio"),
            "avg_volume":    tech.get("avg_volume"),
            "vix":           ctx.get("vix"),
            "breadth_score": ctx.get("breadth_score"),
        }

        score = 0.0
        w = self.weights.get("weights", {})
        for col in ["rsi_zone","vs_sma20","vs_sma50","vol_zone","bb_zone",
                    "market_regime","vix_zone","iwm_vs_sma20"]:
            val = features.get(col, "unknown")
            score += w.get(col, {}).get(val, 0.0)

        return round(score, 3), features

    def should_trade(self, sig: Signal) -> tuple[bool, float, dict, str]:
        """Returns (trade, score, features, reason). Applies universe + score filter."""
        if not sig.passes_universe():
            return False, 0.0, {}, "skip:universe"

        # Earnings proximity check — skip if report within EARNINGS_BUFFER_DAYS
        near, earn_date = _near_earnings(sig.ticker)
        if near:
            log.info(f"  SKIP {sig.ticker}: earnings {earn_date} (within {EARNINGS_BUFFER_DAYS}d)")
            return False, 0.0, {}, f"skip:earnings:{earn_date}"

        score, features = self.evaluate(sig)

        # Minimum volume check
        from bot.config import MIN_DAILY_VOLUME
        avg_vol = features.get("avg_volume", 0) or 0
        if avg_vol < MIN_DAILY_VOLUME:
            log.info(f"  SKIP {sig.ticker}: avg_volume {avg_vol} < {MIN_DAILY_VOLUME}")
            return False, score, features, f"skip:volume:{avg_vol}"

        if score < self.threshold:
            log.info(f"  SKIP {sig.ticker}: score={score} < threshold={self.threshold}")
            return False, score, features, f"skip:score:{score:.2f}"

        log.info(f"  TAKE {sig.ticker}: score={score} regime={features['market_regime']} "
                 f"rsi={features.get('rsi14')} bb={features['bb_zone']}")
        return True, score, features, "approved"

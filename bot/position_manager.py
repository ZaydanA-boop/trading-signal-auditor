"""
Position manager — tracks open positions, updates high-water marks, triggers exits.

State is persisted to positions.json so the bot can restart without losing state.
"""

from __future__ import annotations
import json
import logging
from datetime import datetime
from pathlib import Path

import yfinance as yf
import pandas as pd

log = logging.getLogger(__name__)


class PositionManager:
    def __init__(self, positions_file: Path):
        self._file = positions_file
        self._positions: dict[str, dict] = self._load()

    def _load(self) -> dict:
        if self._file.exists():
            try:
                return json.loads(self._file.read_text())
            except Exception:
                pass
        return {}

    def _save(self) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        self._file.write_text(json.dumps(self._positions, indent=2, default=str))

    @property
    def positions(self) -> dict:
        return self._positions

    def open(self, ticker: str, shares: int, entry_price: float,
             entry_dt: str, sector: str, score: float,
             target_low: float | None = None, target_high: float | None = None) -> None:
        self._positions[ticker] = {
            "ticker":      ticker,
            "shares":      shares,
            "entry_price": entry_price,
            "entry_dt":    entry_dt,
            "sector":      sector,
            "score":       score,
            "target_low":  target_low,
            "target_high": target_high,
            "high_water":  entry_price,
            "notional":    shares * entry_price,
            "status":      "open",
        }
        self._save()
        log.info(f"  OPENED {ticker}: {shares} shares @ ${entry_price:.2f}  "
                 f"notional=${shares*entry_price:.0f}")

    def close(self, ticker: str, exit_price: float, reason: str = "signal") -> dict | None:
        pos = self._positions.pop(ticker, None)
        if pos is None:
            log.warning(f"  close() called for {ticker} but not in positions")
            return None
        pnl_pct = (exit_price / pos["entry_price"] - 1) * 100
        pnl_abs = (exit_price - pos["entry_price"]) * pos["shares"]
        log.info(f"  CLOSED {ticker}: exit=${exit_price:.2f}  "
                 f"pnl={pnl_pct:.1f}%  abs=${pnl_abs:.0f}  reason={reason}")
        self._save()
        return {**pos, "exit_price": exit_price, "exit_dt": datetime.utcnow().isoformat(),
                "pnl_pct": round(pnl_pct, 2), "pnl_abs": round(pnl_abs, 2),
                "exit_reason": reason}

    def update_prices(self) -> dict[str, float]:
        """Fetch current prices for all open positions; update high_water marks."""
        if not self._positions:
            return {}
        tickers = list(self._positions.keys())
        try:
            raw = yf.download(tickers, period="1d", progress=False, auto_adjust=True)
            if isinstance(raw.columns, pd.MultiIndex):
                closes = raw["Close"].iloc[-1].to_dict()
            else:
                closes = {tickers[0]: float(raw["Close"].iloc[-1])} if len(tickers)==1 else {}
        except Exception as e:
            log.warning(f"Price update failed: {e}")
            return {}

        prices = {}
        for ticker, pos in self._positions.items():
            price = closes.get(ticker)
            if price is None or pd.isna(price):
                continue
            price = float(price)
            prices[ticker] = price
            if price > pos.get("high_water", 0):
                self._positions[ticker]["high_water"] = price
        self._save()
        return prices

    def summary(self) -> str:
        if not self._positions:
            return "  No open positions."
        lines = [f"  {'TICKER':<8} {'SHARES':>6} {'ENTRY':>8} {'HWM':>8} {'SECTOR':<14} {'SCORE':>6}"]
        for p in self._positions.values():
            lines.append(
                f"  {p['ticker']:<8} {p['shares']:>6} "
                f"${p['entry_price']:>7.2f} ${p.get('high_water',0):>7.2f} "
                f"{p.get('sector','')::<14} {p.get('score',0):>6.2f}"
            )
        return "\n".join(lines)

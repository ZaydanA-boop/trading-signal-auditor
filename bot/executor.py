"""
Order executor — submits market orders via Alpaca (paper or live).

Paper trading is the default. Switch to live by changing ALPACA_BASE_URL in config.py.
The executor wraps alpaca-trade-api; all orders are market orders at open.

Usage:
  ex = Executor()
  fill = ex.buy("TSSI", 100)
  fill = ex.sell("TSSI", 100)
"""

from __future__ import annotations
import os
import logging
import time
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass
class Fill:
    ticker: str
    side: str           # "buy" | "sell"
    shares: int
    avg_price: float    # actual fill price (0 if simulated)
    order_id: str
    status: str         # "filled" | "pending" | "error" | "simulated"


class Executor:
    def __init__(self, paper: bool = True):
        from bot.config import ALPACA_BASE_URL, ALPACA_API_KEY, ALPACA_SECRET_KEY

        api_key = os.environ.get("ALPACA_API_KEY", ALPACA_API_KEY)
        secret  = os.environ.get("ALPACA_SECRET_KEY", ALPACA_SECRET_KEY)

        if not api_key or not secret:
            log.warning("Alpaca credentials not set — running in SIMULATION mode.")
            self._api = None
            self._sim = True
            return

        try:
            import alpaca_trade_api as tradeapi
            self._api = tradeapi.REST(
                api_key, secret, ALPACA_BASE_URL, api_version="v2"
            )
            account = self._api.get_account()
            mode = "PAPER" if "paper" in ALPACA_BASE_URL else "LIVE"
            log.info(f"Alpaca connected ({mode})  equity=${float(account.equity):.0f}")
            self._sim = False
        except Exception as e:
            log.error(f"Alpaca init failed: {e}  — falling back to SIMULATION.")
            self._api = None
            self._sim = True

    def get_equity(self) -> float:
        if self._sim or self._api is None:
            return 10_000.0   # default simulated equity
        try:
            return float(self._api.get_account().equity)
        except Exception as e:
            log.warning(f"get_equity failed: {e}")
            return 10_000.0

    def buy(self, ticker: str, shares: int) -> Fill:
        return self._submit(ticker, shares, "buy")

    def sell(self, ticker: str, shares: int) -> Fill:
        return self._submit(ticker, shares, "sell")

    def _submit(self, ticker: str, shares: int, side: str) -> Fill:
        if self._sim or self._api is None:
            log.info(f"  [SIM] {side.upper()} {shares} {ticker}")
            return Fill(ticker, side, shares, 0.0, "sim-000", "simulated")

        try:
            order = self._api.submit_order(
                symbol        = ticker,
                qty           = shares,
                side          = side,
                type          = "market",
                time_in_force = "day",
            )
            log.info(f"  ORDER submitted: {side} {shares} {ticker} id={order.id}")

            # Poll for fill (max 30s)
            for _ in range(15):
                time.sleep(2)
                o = self._api.get_order(order.id)
                if o.status == "filled":
                    avg_price = float(o.filled_avg_price or 0)
                    log.info(f"  FILLED {ticker} avg=${avg_price:.2f}")
                    return Fill(ticker, side, shares, avg_price, order.id, "filled")
            return Fill(ticker, side, shares, 0.0, order.id, "pending")

        except Exception as e:
            log.error(f"  ORDER failed {side} {ticker}: {e}")
            return Fill(ticker, side, shares, 0.0, "error", "error")

    def liquidate(self, ticker: str) -> Fill:
        """Close entire position (market sell all shares)."""
        if self._sim or self._api is None:
            return Fill(ticker, "sell", 0, 0.0, "sim-liq", "simulated")
        try:
            self._api.close_position(ticker)
            log.info(f"  LIQUIDATED {ticker}")
            return Fill(ticker, "sell", 0, 0.0, "liq", "filled")
        except Exception as e:
            log.error(f"  liquidate {ticker} failed: {e}")
            return Fill(ticker, "sell", 0, 0.0, "error", "error")

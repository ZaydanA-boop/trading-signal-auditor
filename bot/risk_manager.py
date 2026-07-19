"""
Risk manager — enforces position sizing, sector heat limits, stop losses.

Sizing formula (fractional Kelly):
    position_size = min(kelly_size, MAX_POSITION_PCT) * equity * kelly_fraction
    kelly_fraction = 0.25  (quarter-Kelly for safety)

Stop losses monitored in position_manager.py on each poll cycle.
"""

from __future__ import annotations
import csv
import logging
from dataclasses import dataclass
from datetime import datetime, timezone

log = logging.getLogger(__name__)

KELLY_FRACTION = 0.25   # use quarter-Kelly to reduce variance


@dataclass
class SizingResult:
    ticker: str
    shares: int
    notional: float
    pct_of_equity: float
    reason: str          # "approved" | "rejected:<reason>"

    @property
    def approved(self) -> bool:
        return self.reason == "approved"


class RiskManager:
    def __init__(self, positions: dict):
        """positions: current open positions dict from PositionManager"""
        self._positions = positions

    def _sector_heat(self, sector: str, equity: float) -> float:
        """Current % of equity in a given sector."""
        total = sum(
            p.get("notional", 0)
            for p in self._positions.values()
            if p.get("sector") == sector
        )
        return total / equity if equity > 0 else 0.0

    def _portfolio_heat(self, equity: float) -> float:
        total = sum(p.get("notional", 0) for p in self._positions.values())
        return total / equity if equity > 0 else 0.0

    def _days_since_last_buy(self, ticker: str) -> int | None:
        """Return days since last 'open' event for ticker in trade_log.csv, or None."""
        from bot.config import TRADE_LOG_FILE
        if not TRADE_LOG_FILE.exists():
            return None
        try:
            last_dt = None
            with open(TRADE_LOG_FILE, newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row.get("event") == "open" and row.get("ticker") == ticker:
                        dt = datetime.fromisoformat(row["entry_dt"])
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        if last_dt is None or dt > last_dt:
                            last_dt = dt
            if last_dt is None:
                return None
            now = datetime.now(timezone.utc)
            return (now - last_dt).days
        except Exception:
            return None

    def size(
        self,
        ticker: str,
        entry_price: float,
        sector: str,
        score: float,
        equity: float,
        win_rate: float = 0.55,   # from historical analysis or filtered sample
        avg_win: float  = 25.0,
        avg_loss: float = -10.0,
    ) -> SizingResult:
        from bot.config import (
            MAX_POSITION_PCT, MAX_SECTOR_HEAT_PCT, MAX_PORTFOLIO_HEAT,
            HARD_STOP_LOSS_PCT, SLIPPAGE_PCT_SMALL, SLIPPAGE_PCT_LARGE,
            TICKER_COOLDOWN_DAYS,
        )

        # Cooldown check — prevent re-entry on same ticker too soon
        days_ago = self._days_since_last_buy(ticker)
        if days_ago is not None and days_ago < TICKER_COOLDOWN_DAYS:
            return SizingResult(ticker, 0, 0.0, 0.0,
                                f"rejected:cooldown ({days_ago}d ago, need {TICKER_COOLDOWN_DAYS}d)")

        # Portfolio heat check
        p_heat = self._portfolio_heat(equity)
        if p_heat >= MAX_PORTFOLIO_HEAT:
            return SizingResult(ticker, 0, 0.0, 0.0,
                                f"rejected:portfolio_heat={p_heat:.1%}")

        # Sector heat check
        s_heat = self._sector_heat(sector, equity)
        if s_heat >= MAX_SECTOR_HEAT_PCT:
            return SizingResult(ticker, 0, 0.0, 0.0,
                                f"rejected:sector_heat_{sector}={s_heat:.1%}")

        # Duplicate position check
        if ticker in self._positions:
            return SizingResult(ticker, 0, 0.0, 0.0,
                                "rejected:already_in_position")

        # Kelly sizing
        b = abs(avg_win / avg_loss) if avg_loss != 0 else 2.5
        kelly_raw = (b * win_rate - (1 - win_rate)) / b
        kelly_pct = max(0.0, kelly_raw) * KELLY_FRACTION   # quarter-Kelly

        # Cap at MAX_POSITION_PCT
        pos_pct   = min(kelly_pct, MAX_POSITION_PCT)

        # Slippage-adjusted entry
        slip = SLIPPAGE_PCT_SMALL if entry_price < 5 else SLIPPAGE_PCT_LARGE
        adj_entry = entry_price * (1 + slip)

        notional = equity * pos_pct
        shares   = max(1, int(notional / adj_entry))
        actual_notional = shares * adj_entry
        actual_pct = actual_notional / equity

        # Re-check portfolio heat with new position
        if (p_heat + actual_pct) > MAX_PORTFOLIO_HEAT:
            # Trim shares to fit under limit
            room     = (MAX_PORTFOLIO_HEAT - p_heat) * equity
            shares   = max(1, int(room / adj_entry))
            actual_notional = shares * adj_entry
            actual_pct = actual_notional / equity

        log.info(
            f"  SIZE {ticker}: shares={shares} notional=${actual_notional:.0f} "
            f"({actual_pct:.1%} equity)  Kelly={kelly_pct:.1%} slip={slip:.1%}"
        )
        return SizingResult(ticker, shares, actual_notional, actual_pct, "approved")

    def check_stop(self, ticker: str, current_price: float, position: dict) -> bool:
        """Return True if the position should be stopped out."""
        from bot.config import HARD_STOP_LOSS_PCT, TRAILING_STOP_PCT
        entry = position.get("entry_price", 0)
        if not entry:
            return False

        pnl_pct = (current_price / entry) - 1

        # Hard stop
        if pnl_pct <= HARD_STOP_LOSS_PCT:
            log.warning(f"  STOP-LOSS {ticker}: pnl={pnl_pct:.1%} <= {HARD_STOP_LOSS_PCT:.1%}")
            return True

        # Trailing stop
        if TRAILING_STOP_PCT:
            high_water = position.get("high_water", entry)
            trail_level = high_water * (1 - TRAILING_STOP_PCT)
            if current_price <= trail_level:
                log.warning(f"  TRAIL-STOP {ticker}: price={current_price:.2f} <= {trail_level:.2f}")
                return True

        return False

    def check_time_exit(self, position: dict) -> bool:
        """Return True if the position has been held past TIME_EXIT_DAYS."""
        from bot.config import TIME_EXIT_DAYS
        import pandas as pd
        entry_dt = position.get("entry_dt")
        if not entry_dt:
            return False
        age_days = (pd.Timestamp.utcnow() - pd.Timestamp(entry_dt)).days
        if age_days >= TIME_EXIT_DAYS:
            log.info(f"  TIME-EXIT: held {age_days} days >= {TIME_EXIT_DAYS}")
            return True
        return False

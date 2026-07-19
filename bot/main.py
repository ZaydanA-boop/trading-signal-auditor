"""
Trading bot main loop.

Architecture:
  SignalMonitor -> Scorer -> RiskManager -> Executor -> PositionManager
                                                           |
                                           (every hour) -> stop/time-exit checks

Run modes:
  python -m bot.main                  # live (or paper) trading loop
  python -m bot.main --paper          # force paper mode
  python -m bot.main --dry-run        # score signals but never submit orders
  python -m bot.main --inject "Buy $TSSI at 14 target 19"   # one-shot signal

Inject a signal from another terminal while bot is running:
  python -m bot.signal_monitor --inject "Buy $BBAI at 8.5 target 12"
"""

from __future__ import annotations
import sys
import os
import csv


def _load_dotenv() -> None:
    env_file = os.path.join(os.path.dirname(__file__), "..", ".env")
    env_file = os.path.normpath(env_file)
    if not os.path.exists(env_file):
        return
    with open(env_file, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()
import json
import logging
import argparse
import threading
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from bot.config import (
    POSITIONS_FILE, TRADE_LOG_FILE, SIGNAL_LOG_FILE, BOT_LOG_FILE,
    POSITION_CHECK_HOURS, ALPACA_BASE_URL,
)
from bot.signal_monitor import SignalMonitor, Signal, inject_signal
from bot.scorer         import Scorer
from bot.risk_manager   import RiskManager
from bot.executor       import Executor
from bot.position_manager import PositionManager
from deep_analysis      import classify_sector   # reuse sector map

# ── Logging ───────────────────────────────────────────────────────────────────
BOT_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(BOT_LOG_FILE, encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)


# ── Trade log ─────────────────────────────────────────────────────────────────

def _append_csv(path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(record.keys()))
        if write_header:
            w.writeheader()
        w.writerow(record)

def append_trade_log(record: dict) -> None:
    _append_csv(TRADE_LOG_FILE, record)

def append_signal_log(sig: "Signal", action: str, score: float,
                      reason: str, features: dict) -> None:
    _append_csv(SIGNAL_LOG_FILE, {
        "dt":          sig.dt,
        "ticker":      sig.ticker,
        "price":       sig.price,
        "signal_type": sig.type,
        "score":       round(score, 3),
        "action":      action,
        "reason":      reason,
        "regime":      features.get("market_regime", ""),
        "vix_zone":    features.get("vix_zone", ""),
        "rsi_zone":    features.get("rsi_zone", ""),
        "rsi14":       features.get("rsi14", ""),
        "vs_sma20":    features.get("vs_sma20", ""),
        "vs_sma50":    features.get("vs_sma50", ""),
        "vol_zone":    features.get("vol_zone", ""),
        "bb_zone":     features.get("bb_zone", ""),
        "raw":         sig.raw[:80],
    })


# ── Position monitoring thread ────────────────────────────────────────────────

def position_monitor_loop(pm: PositionManager, rm: RiskManager,
                           ex: Executor, dry_run: bool) -> None:
    while True:
        time.sleep(POSITION_CHECK_HOURS * 3600)
        log.info("=== Position check ===")
        prices = pm.update_prices()
        for ticker, price in prices.items():
            pos = pm.positions.get(ticker)
            if pos is None:
                continue

            exit_reason = None
            if rm.check_stop(ticker, price, pos):
                exit_reason = "stop_loss"
            elif rm.check_time_exit(pos):
                exit_reason = "time_exit"

            if exit_reason:
                if not dry_run:
                    fill = ex.liquidate(ticker)
                    closed = pm.close(ticker, fill.avg_price or price, exit_reason)
                    if closed:
                        append_trade_log(closed)
                else:
                    log.info(f"  [DRY-RUN] would close {ticker} ({exit_reason})")

        log.info(f"Positions:\n{pm.summary()}")


# ── Signal handler ────────────────────────────────────────────────────────────

def handle_sell(sig: Signal, pm: PositionManager, ex: Executor,
                dry_run: bool) -> None:
    ticker = sig.ticker
    if not ticker or ticker not in pm.positions:
        log.info(f"  SELL {ticker}: not in positions, skipping")
        return

    pos = pm.positions[ticker]
    shares = pos["shares"]
    if sig.fraction == "half":
        shares = max(1, shares // 2)

    log.info(f"  SELL signal: {ticker} {shares} shares (fraction={sig.fraction})")
    if not dry_run:
        fill = ex.sell(ticker, shares)
        if sig.fraction == "half":
            pm.positions[ticker]["shares"] -= shares
            pm.positions[ticker]["notional"] = pm.positions[ticker]["shares"] * (fill.avg_price or sig.price)
        else:
            closed = pm.close(ticker, fill.avg_price or sig.price, "signal")
            if closed:
                append_trade_log(closed)
    else:
        log.info(f"  [DRY-RUN] would sell {shares} {ticker}")


def handle_buy(sig: Signal, scorer: Scorer, pm: PositionManager,
               ex: Executor, dry_run: bool) -> None:
    trade, score, features, reason = scorer.should_trade(sig)
    sig.score = score

    log.info(
        f"  BUY {sig.ticker} @ ${sig.price:.2f}  score={score:.2f}  "
        f"regime={features.get('market_regime','?')}  "
        f"rsi={features.get('rsi_zone','?')}  bb={features.get('bb_zone','?')}"
    )

    if not trade:
        append_signal_log(sig, f"SKIP", score, reason, features)
        return

    equity = ex.get_equity()
    sector = classify_sector(sig.ticker)
    rm     = RiskManager(pm.positions)

    sizing = rm.size(
        ticker      = sig.ticker,
        entry_price = sig.price,
        sector      = sector,
        score       = score,
        equity      = equity,
    )

    if not sizing.approved:
        log.info(f"  RISK BLOCK: {sizing.reason}")
        append_signal_log(sig, "RISK_BLOCK", score, sizing.reason, features)
        return

    log.info(f"  APPROVED: {sizing.shares} shares  ${sizing.notional:.0f}  "
             f"({sizing.pct_of_equity:.1%} equity)")

    if not dry_run:
        fill = ex.buy(sig.ticker, sizing.shares)
        actual_price = fill.avg_price if fill.avg_price > 0 else sig.price
        pm.open(
            ticker      = sig.ticker,
            shares      = sizing.shares,
            entry_price = actual_price,
            entry_dt    = sig.dt,
            sector      = sector,
            score       = score,
            target_low  = sig.target_low,
            target_high = sig.target_high,
        )
        append_trade_log({
            "event": "open", "ticker": sig.ticker, "shares": sizing.shares,
            "entry_price": actual_price, "entry_dt": sig.dt, "score": score,
            "sector": sector, "fill_status": fill.status,
            **{k: v for k, v in features.items() if isinstance(v, (str, int, float, type(None)))},
        })
        append_signal_log(sig, "TAKE", score, "approved", features)
    else:
        log.info(f"  [DRY-RUN] would buy {sizing.shares} {sig.ticker}")
        append_signal_log(sig, "TAKE(dry-run)", score, "approved", features)


# ── Main ──────────────────────────────────────────────────────────────────────

def main(paper: bool = True, dry_run: bool = False) -> None:
    if paper:
        os.environ.setdefault("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

    log.info("=" * 60)
    log.info(f"Bot starting  paper={paper}  dry_run={dry_run}")
    log.info("=" * 60)

    pm     = PositionManager(POSITIONS_FILE)
    ex     = Executor(paper=paper)
    scorer = Scorer()

    # Start position monitor thread
    rm = RiskManager(pm.positions)
    t  = threading.Thread(
        target=position_monitor_loop,
        args=(pm, rm, ex, dry_run),
        daemon=True,
    )
    t.start()

    log.info(f"Current positions:\n{pm.summary()}")

    monitor = SignalMonitor()
    for sig in monitor.stream():
        if sig.type == "BUY":
            handle_buy(sig, scorer, pm, ex, dry_run)
        elif sig.type == "SELL":
            handle_sell(sig, pm, ex, dry_run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trading bot")
    parser.add_argument("--paper",   action="store_true", default=True)
    parser.add_argument("--live",    action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--inject",  help="Inject a one-shot signal and exit")
    args = parser.parse_args()

    if args.inject:
        inject_signal(args.inject)
    else:
        main(paper=not args.live, dry_run=args.dry_run)

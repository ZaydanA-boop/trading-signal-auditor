"""
Signal monitor — watches SIGNAL_INBOX for new buy/sell signals.

Input sources (pick one, extend as needed):
  A. File watcher   : Another process writes JSON lines to signal_inbox.jsonl
  B. CLI injection  : `python -m bot.signal_monitor --inject "Buy $AAPL at 150 target 170"`
  C. WhatsApp relay : A phone-side script (e.g., Tasker + ADB) appends messages to the file

Signal schema (same as signals_parsed.json):
  {"type":"BUY","ticker":"KULR","price":2.45,"target_low":2.8,"target_high":3.25,
   "dt":"2025-02-11T08:37:36","raw":"Buy $KULR at $2.45 can hit 2.8-3.25"}

Usage:
  # Start the monitor (blocks, yields Signal objects):
  for sig in SignalMonitor().stream():
      print(sig)

  # Inject a raw text signal from CLI:
  python -m bot.signal_monitor --inject "Buy $TSSI at 14.85 can hit 17.80-19.50"
"""

from __future__ import annotations
import sys
import json
import time
import argparse
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Generator

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from bot.config import SIGNAL_INBOX, BOT_LOG_FILE
from parse_signals import try_buy, try_sell, is_valid_ticker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [MONITOR] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(BOT_LOG_FILE, encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)


@dataclass
class Signal:
    type: str            # "BUY" | "SELL"
    ticker: str | None
    price: float
    target_low: float | None  = None
    target_high: float | None = None
    fraction: str             = "all"
    dt: str                   = field(default_factory=lambda: datetime.utcnow().isoformat())
    raw: str                   = ""
    score: float               = 0.0
    source: str                = "inbox"

    def is_options(self) -> bool:
        from bot.config import OPTIONS_KEYWORDS
        return any(kw in self.raw.lower() for kw in OPTIONS_KEYWORDS)

    def passes_universe(self) -> bool:
        from bot.config import MIN_PRICE, MAX_PRICE, EXCLUDED_TICKERS
        if not self.ticker or not is_valid_ticker(self.ticker):
            return False
        if self.ticker in EXCLUDED_TICKERS:
            return False
        if not (MIN_PRICE <= self.price <= MAX_PRICE):
            return False
        if self.is_options():
            return False
        return True

    def to_dict(self) -> dict:
        return {
            "type": self.type, "ticker": self.ticker, "price": self.price,
            "target_low": self.target_low, "target_high": self.target_high,
            "fraction": self.fraction, "dt": self.dt, "raw": self.raw,
            "score": self.score, "source": self.source,
        }


def parse_raw_text(text: str) -> Signal | None:
    """Parse a free-text signal string into a Signal object."""
    # Try sell first, then buy (mirrors parse_signals.py logic)
    import re
    lower = text.lower()
    result = None
    if re.search(r"\b(sell|exit|book profit)\b", lower):
        result = try_sell(text)
    if result is None and re.search(r"\b(buy|grab|looks good|looks great)\b", lower):
        result = try_buy(text)
    if result is None:
        return None

    return Signal(
        type        = result["type"],
        ticker      = result.get("ticker"),
        price       = result.get("price", 0.0),
        target_low  = result.get("target_low"),
        target_high = result.get("target_high"),
        fraction    = result.get("fraction", "all"),
        dt          = datetime.utcnow().isoformat(),
        raw         = text[:200],
        source      = "cli",
    )


class SignalMonitor:
    def __init__(self):
        SIGNAL_INBOX.parent.mkdir(parents=True, exist_ok=True)
        if not SIGNAL_INBOX.exists():
            SIGNAL_INBOX.write_text("")
        self._offset = SIGNAL_INBOX.stat().st_size  # skip existing lines on startup

    def stream(self) -> Generator[Signal, None, None]:
        from bot.config import SIGNAL_POLL_SECONDS
        log.info(f"Watching {SIGNAL_INBOX} for new signals …")
        while True:
            yield from self._drain()
            time.sleep(SIGNAL_POLL_SECONDS)

    def _drain(self) -> Generator[Signal, None, None]:
        size = SIGNAL_INBOX.stat().st_size
        if size <= self._offset:
            return
        with open(SIGNAL_INBOX, encoding="utf-8") as fh:
            fh.seek(self._offset)
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                sig = self._parse_line(line)
                if sig:
                    log.info(f"New signal: {sig.type} {sig.ticker} @ {sig.price}")
                    yield sig
        self._offset = size

    @staticmethod
    def _parse_line(line: str) -> Signal | None:
        try:
            d = json.loads(line)
            return Signal(
                type        = d.get("type","BUY"),
                ticker      = d.get("ticker"),
                price       = float(d.get("price", 0)),
                target_low  = d.get("target_low"),
                target_high = d.get("target_high"),
                fraction    = d.get("fraction","all"),
                dt          = d.get("dt", datetime.utcnow().isoformat()),
                raw         = d.get("raw",""),
                source      = "inbox",
            )
        except (json.JSONDecodeError, ValueError):
            # Try parsing as raw text
            return parse_raw_text(line)


def inject_signal(text: str) -> None:
    """Append a raw text or JSON signal to the inbox file."""
    SIGNAL_INBOX.parent.mkdir(parents=True, exist_ok=True)
    sig = parse_raw_text(text)
    if sig is None:
        print(f"Could not parse signal: {text}")
        return
    with open(SIGNAL_INBOX, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(sig.to_dict()) + "\n")
    print(f"Injected: {sig.type} {sig.ticker} @ {sig.price}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inject", help="Parse and inject a raw signal text")
    args = parser.parse_args()

    if args.inject:
        inject_signal(args.inject)
    else:
        for sig in SignalMonitor().stream():
            print(sig)

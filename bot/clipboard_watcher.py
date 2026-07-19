"""
Clipboard watcher — automatically injects signals when you copy messages from WhatsApp Desktop.

Workflow:
  1. Start the bot:  python -m bot.main --paper
  2. Start this:     python -m bot.clipboard_watcher   (separate terminal, leave running)
  3. Copy any message from WhatsApp Desktop (right-click -> Copy)
  4. Done. If it's a buy/sell signal it appears in signal_inbox.jsonl within 2 seconds.

The watcher only reacts when clipboard content changes and only injects if the text
parses as a valid BUY or SELL signal. Noise (non-signal messages) is silently ignored.
"""

from __future__ import annotations
import sys
import os
import time
import json
import logging
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import pyperclip
except ImportError:
    print("pyperclip not installed. Run: pip install pyperclip")
    sys.exit(1)

from bot.config import SIGNAL_INBOX, BOT_LOG_FILE
from bot.signal_monitor import parse_raw_text, inject_signal

POLL_INTERVAL = 2  # seconds between clipboard checks

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [CLIPBOARD] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


def _clean(text: str) -> str:
    """Strip WhatsApp timestamp prefix if present: [6/19/25, 9:14:23 AM] ~ Sender: ..."""
    if "] ~ " in text:
        text = text.split("] ~ ", 1)[-1]
        if ": " in text:
            text = text.split(": ", 1)[-1]
    return text.strip()


def watch() -> None:
    SIGNAL_INBOX.parent.mkdir(parents=True, exist_ok=True)
    log.info(f"Clipboard watcher started. Watching for buy/sell signals...")
    log.info(f"Signals will be written to: {SIGNAL_INBOX}")
    log.info("Copy any WhatsApp message to inject it. Ctrl+C to stop.")
    print()

    last_seen = ""
    try:
        last_seen = pyperclip.paste() or ""
    except Exception:
        pass

    while True:
        time.sleep(POLL_INTERVAL)
        try:
            current = pyperclip.paste() or ""
        except Exception:
            continue

        if current == last_seen or not current.strip():
            continue

        last_seen = current
        text = _clean(current)

        sig = parse_raw_text(text)
        if sig is None:
            log.debug(f"No signal in clipboard: {text[:60]!r}")
            continue

        # Write to inbox
        with open(SIGNAL_INBOX, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(sig.to_dict()) + "\n")

        ts = datetime.now().strftime("%H:%M:%S")
        print(f"\n[{ts}] Detected {sig.type} signal:")
        print(f"  Ticker : {sig.ticker}")
        print(f"  Price  : ${sig.price:.2f}")
        if sig.target_low:
            print(f"  Target : {sig.target_low}" + (f" - {sig.target_high}" if sig.target_high else ""))
        print(f"  Raw    : {text[:80]}")
        print(f"  -> Written to inbox. Bot will pick it up within 30 seconds.")
        print()


if __name__ == "__main__":
    watch()

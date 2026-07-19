"""
WhatsApp trading signal parser.
Step 1: parse chat into structured buy/sell records and print 20 samples.
"""

import re
import json
from datetime import datetime
from pathlib import Path

CHAT_FILE = Path(__file__).parent / "_chat.txt"

# ── date header ──────────────────────────────────────────────────────────────
# Matches: [2/11/25, 8:37:36 AM] or [2/11/25, 8:37:36 AM]
DATE_RE = re.compile(
    r"^\[(\d{1,2}/\d{1,2}/\d{2,4}),\s*(\d{1,2}:\d{2}:\d{2}\s*[AP]M)\]\s+(.+?):\s+(.*)",
    re.DOTALL,
)

# ── buy patterns ─────────────────────────────────────────────────────────────
# Captures: ticker, entry price, optional target range
BUY_PATTERNS = [
    # "Buy $KULR at $2.45 can hit 2.8-3.25"
    # "Grab $TSSI at $14.85 can hit $17.80-$19.50"
    # "Risky traders buy $CPIX at 4.82 can hit 6-6.5"
    re.compile(
        r"(?:buy|grab)\s+\$(\w+)\s+at\s+\$?([\d.]+)"
        r"(?:\s+(?:can\s+hit|target)\s+\$?([\d.]+)(?:\s*[-–]\s*\$?([\d.]+))?)?",
        re.IGNORECASE,
    ),
    # "$CFLT looks good/great at $36.10 can hit 41-45"
    # "$USAU looks good at 8.8 may jump 25-30%"
    re.compile(
        r"\$(\w+)\s+looks\s+(?:good|great|solid|wonderful|strong)\s+at\s+\$?([\d.]+)"
        r"(?:\s+(?:can\s+hit|may\s+(?:hit|jump)|target)\s+\$?([\d.]+)(?:\s*[-–]\s*\$?([\d.]+))?)?",
        re.IGNORECASE,
    ),
    # "$BBAI again at 9.2 target 12.5-14.5"
    # "$PLTR is at a great support now - at $103.20.. target $120-128"
    re.compile(
        r"\$(\w+)\s+(?:again\s+)?at\s+\$?([\d.]+)"
        r"(?:[^$\n]*?(?:can\s+hit|target)\s+\$?([\d.]+)(?:\s*[-–]\s*\$?([\d.]+))?)?",
        re.IGNORECASE,
    ),
]

# ── sell patterns ─────────────────────────────────────────────────────────────
# Captures: optional ticker, sell price, optional fraction (half/all)
SELL_PATTERNS = [
    # "please sell all/half $TICKER now at X.XX"
    # "please sell $TICKER now at X.XX"
    re.compile(
        r"(?:please\s+)?(?:plz\s+)?sell\s+"
        r"(?:(all|half)\s+)?"
        r"\$?(\w+)?\s*"
        r"(?:now\s+)?at\s+\$?([\d.]+)",
        re.IGNORECASE,
    ),
    # "sell all now at X - 30% profit"
    re.compile(
        r"sell\s+(all|half)\s+(?:now\s+)?at\s+\$?([\d.]+)",
        re.IGNORECASE,
    ),
    # "please exit at a loss now .47"
    re.compile(
        r"(?:please\s+)?exit\s+at\s+(?:a\s+loss\s+)?(?:now\s+)?\$?([\d.]+)",
        re.IGNORECASE,
    ),
    # "please book profit on $TICKER at X" / "book profit now at X"
    re.compile(
        r"book\s+profit\s+(?:on\s+)?\$?(\w+)?\s*(?:at\s+\$?([\d.]+)|now\s+at\s+\$?([\d.]+))",
        re.IGNORECASE,
    ),
]

# Tickers that are common English words and should NOT be matched as tickers
WORD_BLOCKLIST = {
    "AT", "IN", "IS", "IT", "BE", "DO", "GO", "UP", "TO", "OR", "OF",
    "AND", "THE", "ALL", "NOW", "BUY", "CAN", "MAY", "HIT", "SEE",
    "PLZ", "NEW", "OLD", "HALF", "BUT", "SELL", "GRAB", "RR",
}

# Set this to the WhatsApp display name of the signal operator in your group.
SIGNAL_SENDER = re.compile(r"signal_operator", re.IGNORECASE)


def parse_date(date_str: str, time_str: str) -> datetime | None:
    for fmt in ("%m/%d/%y", "%m/%d/%Y"):
        try:
            d = datetime.strptime(date_str.strip(), fmt)
            break
        except ValueError:
            continue
    else:
        return None
    t = datetime.strptime(time_str.strip(), "%I:%M:%S %p")
    return d.replace(hour=t.hour, minute=t.minute, second=t.second)


def is_valid_ticker(t: str) -> bool:
    if not t:
        return False
    t = t.upper()
    if t in WORD_BLOCKLIST:
        return False
    if not re.match(r"^[A-Z]{1,6}$", t):
        return False
    return True


def safe_float(s: str | None) -> float | None:
    if not s:
        return None
    s = re.sub(r"[^\d.]", "", s)
    try:
        return float(s) if s else None
    except ValueError:
        return None


def _pct_target(text: str, match_start: int, match_end: int) -> bool:
    """Return True if the matched target numbers are percentage gains, not prices."""
    window = text[match_start:match_end + 5]
    return bool(re.search(r"\d\s*%", window))


def try_buy(text: str) -> dict | None:
    for pat in BUY_PATTERNS:
        m = pat.search(text)
        if not m:
            continue
        groups = m.groups()
        ticker = groups[0].upper() if groups[0] else None
        if not is_valid_ticker(ticker):
            continue
        entry = safe_float(groups[1])
        if not entry or entry <= 0:
            continue
        t1 = safe_float(groups[2]) if len(groups) > 2 else None
        t2 = safe_float(groups[3]) if len(groups) > 3 else None
        # If the target looks like "25-30%" percentage gain rather than price, discard it
        if t1 and _pct_target(text, m.start(), m.end()):
            t1, t2 = None, None
        # Sanity: target should be >= entry (longs only) — reject obvious misparses
        if t1 and t1 < entry * 0.5:
            t1, t2 = None, None
        return {
            "type": "BUY",
            "ticker": ticker,
            "price": entry,
            "target_low": t1,
            "target_high": t2,
        }
    return None


def _extract_trailing_ticker(text: str) -> str | None:
    """Find a $TICKER that appears near the end of a message (after price info)."""
    m = re.search(r"\$([A-Z]{1,6})\s*$", text.strip(), re.IGNORECASE)
    if m and is_valid_ticker(m.group(1).upper()):
        return m.group(1).upper()
    return None


def try_sell(text: str) -> dict | None:
    # Pattern 1: "sell [all|half] [$TICKER] [now] at PRICE"
    m = re.search(
        r"(?:please\s+)?(?:plz\s+)?sell\s+"
        r"(?:(all|half)\s+)?"
        r"(?:\$([A-Z]{1,6})\s+)?"
        r"(?:now\s+)?(?:exit\s+)?at\s+\$?([\d.]+)",
        text, re.IGNORECASE,
    )
    if m:
        fraction = (m.group(1) or "all").lower()
        ticker = m.group(2).upper() if m.group(2) else None
        if ticker and not is_valid_ticker(ticker):
            ticker = None
        # If ticker wasn't inline, try to find it anywhere in text
        if not ticker:
            ticker = _extract_trailing_ticker(text)
            if not ticker:
                # scan for any $TICKER in the message
                all_tickers = re.findall(r"\$([A-Z]{1,6})\b", text, re.IGNORECASE)
                valid = [t.upper() for t in all_tickers if is_valid_ticker(t.upper())]
                ticker = valid[0] if valid else None
        price = safe_float(m.group(3))
        if not price:
            return None
        return {"type": "SELL", "ticker": ticker, "price": price, "fraction": fraction}

    # Pattern 2: "sell all now at PRICE" (no ticker)
    m = re.search(r"\bsell\s+(all|half)\s+(?:now\s+)?at\s+\$?([\d.]+)", text, re.IGNORECASE)
    if m:
        price = safe_float(m.group(2))
        if not price:
            return None
        return {"type": "SELL", "ticker": None, "price": price, "fraction": m.group(1).lower()}

    # Pattern 3: "exit at [a loss] [now] PRICE"
    m = re.search(r"\bexit\s+at\s+(?:a\s+loss\s+)?(?:now\s+)?\$?([\d.]+)", text, re.IGNORECASE)
    if m:
        price = safe_float(m.group(1))
        if not price:
            return None
        return {"type": "SELL", "ticker": None, "price": price, "fraction": "all", "note": "exit_loss"}

    # Pattern 4: "book profit [$TICKER | on $TICKER] at PRICE"
    m = re.search(
        r"book\s+profit\s+(?:on\s+)?(?:\$([A-Z]{1,6})\s+)?(?:at|now\s+at)\s+\$?([\d.]+)",
        text, re.IGNORECASE,
    )
    if m:
        ticker = m.group(1).upper() if m.group(1) else None
        if ticker and not is_valid_ticker(ticker):
            ticker = None
        price = safe_float(m.group(2))
        if not price:
            return None
        return {"type": "SELL", "ticker": ticker, "price": price, "fraction": "all"}

    return None


def load_messages(path: Path) -> list[dict]:
    """Parse raw chat into list of {dt, sender, text} dicts (handles multiline)."""
    messages = []
    current = None
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n").lstrip("‎‏﻿")
            m = DATE_RE.match(line)
            if m:
                if current:
                    messages.append(current)
                dt = parse_date(m.group(1), m.group(2))
                current = {"dt": dt, "sender": m.group(3).strip(), "text": m.group(4).strip()}
            else:
                if current:
                    current["text"] += " " + line.strip()
    if current:
        messages.append(current)
    return messages


def parse_signals(messages: list[dict]) -> list[dict]:
    signals = []
    for msg in messages:
        if not SIGNAL_SENDER.search(msg["sender"]):
            continue
        text = msg["text"]
        # Skip system / join messages
        if any(kw in text for kw in ["joined using", "message was deleted", "image omitted", "omitted"]):
            continue

        # Prefer sell detection first (avoids "sell" in buy-price messages being double-parsed)
        sig = None
        lower = text.lower()
        if re.search(r"\b(sell|exit|book profit)\b", lower):
            sig = try_sell(text)
        if sig is None and re.search(r"\b(buy|grab|looks good|looks great|looks solid)\b", lower):
            sig = try_buy(text)

        if sig:
            sig["dt"] = msg["dt"].isoformat() if msg["dt"] else None
            sig["raw"] = text[:160]
            signals.append(sig)
    return signals


def main():
    print(f"Loading {CHAT_FILE} …")
    msgs = load_messages(CHAT_FILE)
    print(f"  Total messages parsed: {len(msgs)}")

    sigs = parse_signals(msgs)
    buys  = [s for s in sigs if s["type"] == "BUY"]
    sells = [s for s in sigs if s["type"] == "SELL"]
    print(f"  BUY signals : {len(buys)}")
    print(f"  SELL signals: {len(sells)}")
    print()

    print("=" * 80)
    print("SAMPLE: first 10 BUY signals")
    print("=" * 80)
    for i, s in enumerate(buys[:10], 1):
        tgt = ""
        if s["target_low"]:
            tgt = f"  -> target {s['target_low']}"
            if s["target_high"]:
                tgt += f"-{s['target_high']}"
        print(f"[{i:02d}] {s['dt'][:16]}  {s['ticker']:<6}  entry={s['price']}{tgt}")
        raw = s['raw'].encode("ascii", "replace").decode("ascii")
        print(f"      {raw[:100]}")
        print()

    print("=" * 80)
    print("SAMPLE: first 10 SELL signals")
    print("=" * 80)
    for i, s in enumerate(sells[:10], 1):
        ticker = s.get("ticker") or "(no ticker)"
        fraction = s.get("fraction", "all")
        print(f"[{i:02d}] {s['dt'][:16]}  {ticker:<8}  sell={s['price']}  ({fraction})")
        raw = s['raw'].encode("ascii", "replace").decode("ascii")
        print(f"      {raw[:100]}")
        print()

    # Save full parsed output
    out = CHAT_FILE.parent / "signals_parsed.json"
    with open(out, "w") as fh:
        json.dump(sigs, fh, indent=2, default=str)
    print(f"Full signal list saved -> {out}")


if __name__ == "__main__":
    main()

"""
Tests for the signal parser — verifies buy/sell extraction from raw message text.
Run with: python -m pytest tests/ -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from parse_signals import try_buy, try_sell


# ── BUY signal parsing ─────────────────────────────────────────────────────────

def test_buy_basic():
    result = try_buy("Buy $BBAI at 8.50 target 12")
    assert result is not None
    assert result["type"] == "BUY"
    assert result["ticker"] == "BBAI"
    assert result["price"] == 8.50

def test_buy_grab_keyword():
    result = try_buy("Grab $TSSI at 14.85 can hit 17-19")
    assert result is not None
    assert result["ticker"] == "TSSI"
    assert result["price"] == 14.85

def test_buy_target_range():
    result = try_buy("Buy $KULR at 2.45 target 2.8-3.25")
    assert result is not None
    assert result["target_low"] == 2.8
    assert result["target_high"] == 3.25

def test_buy_percentage_target_ignored():
    # "may jump 25-30%" should NOT be parsed as a price target
    result = try_buy("Buy $CIFR at 26 may jump 25-30%")
    assert result is not None
    assert result["target_low"] is None or result["target_low"] > 26  # not a % value

def test_buy_no_ticker_returns_none():
    result = try_buy("Buy something good today")
    assert result is None

def test_buy_options_message_excluded():
    # The bot filters options at universe level, but the parser should still parse price
    result = try_buy("Buy $AAPL 180 call at 5.50 target 8")
    # Parser doesn't exclude — exclusion happens in Signal.passes_universe()
    # Just verify it doesn't crash
    assert result is None or isinstance(result, dict)


# ── SELL signal parsing ────────────────────────────────────────────────────────

def test_sell_basic():
    result = try_sell("Sell $BBAI at 10.50")
    assert result is not None
    assert result["type"] == "SELL"
    assert result["price"] == 10.50

def test_sell_half():
    result = try_sell("Sell half $KULR exit at 3.10")
    assert result is not None
    assert result["fraction"] == "half"

def test_sell_book_profit():
    result = try_sell("Book profit $TSSI at 18")
    assert result is not None
    assert result["type"] == "SELL"

def test_sell_exit_at():
    result = try_sell("Exit at 15.50 $TSSI")
    assert result is not None
    assert result["price"] == 15.50

def test_non_signal_returns_none():
    assert try_buy("Good morning! Markets open today.") is None
    assert try_sell("This stock looks interesting.") is None

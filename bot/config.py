"""
Central configuration for the trading bot.
Edit this file to switch between paper and live trading.
"""

from pathlib import Path

ROOT = Path(__file__).parent.parent

# ── Broker ────────────────────────────────────────────────────────────────────
# Alpaca credentials — set via environment variables, never hard-code.
# Paper trading: set ALPACA_BASE_URL = "https://paper-api.alpaca.markets"
# Live trading:  set ALPACA_BASE_URL = "https://api.alpaca.markets"
ALPACA_API_KEY    = ""   # set from env: os.environ["ALPACA_API_KEY"]
ALPACA_SECRET_KEY = ""   # set from env: os.environ["ALPACA_SECRET_KEY"]
ALPACA_BASE_URL   = "https://paper-api.alpaca.markets"  # PAPER by default

# ── Signal source ─────────────────────────────────────────────────────────────
# The bot watches this file for new signal lines.
# Format: one JSON object per line (same schema as signals_parsed.json).
# Alternatively feed from a Telegram bot or email parser that writes here.
SIGNAL_INBOX = ROOT / "bot" / "signal_inbox.jsonl"

# ── Scoring ───────────────────────────────────────────────────────────────────
SCORE_WEIGHTS_FILE  = ROOT / "score_weights.json"
MIN_SCORE_THRESHOLD = 0.0   # override with score_weights.json["meta"]["optimal_threshold"]

# ── Risk management ───────────────────────────────────────────────────────────
MAX_POSITION_PCT     = 0.03   # max 3% of portfolio equity per trade
MAX_SECTOR_HEAT_PCT  = 0.15   # max 15% of equity in one sector at once
MAX_PORTFOLIO_HEAT   = 0.30   # max 30% of equity deployed simultaneously
HARD_STOP_LOSS_PCT   = -0.10  # -10% stop loss from entry
TRAILING_STOP_PCT    = None   # e.g. 0.08 for 8% trailing stop; None = disabled
TIME_EXIT_DAYS       = 30     # force-close position if no exit signal in 30 days
MIN_DAILY_VOLUME     = 200_000  # skip tickers with avg daily volume < this

# Slippage budget: subtracted from expected return for sizing decisions
SLIPPAGE_PCT_SMALL   = 0.015  # 1.5% for price < $5 (wide spread micro-caps)
SLIPPAGE_PCT_LARGE   = 0.005  # 0.5% for price >= $10

# ── Universe filters ──────────────────────────────────────────────────────────
MIN_PRICE            = 0.30   # skip penny stocks below this
MAX_PRICE            = 500.0  # skip very high-priced stocks (options territory)
EXCLUDED_TICKERS     = {"TSLA"}  # tickers to never trade (e.g., too volatile)
OPTIONS_KEYWORDS     = ["call", "put", "strike", "expiry"]  # skip option signals

# ── Trade filters ─────────────────────────────────────────────────────────────
EARNINGS_BUFFER_DAYS = 7    # skip signals within N days of earnings report
TICKER_COOLDOWN_DAYS = 5    # skip re-entry on same ticker within N days of last buy

# ── State files ───────────────────────────────────────────────────────────────
POSITIONS_FILE   = ROOT / "bot" / "positions.json"
TRADE_LOG_FILE   = ROOT / "bot" / "trade_log.csv"
SIGNAL_LOG_FILE  = ROOT / "bot" / "signal_log.csv"
BOT_LOG_FILE     = ROOT / "bot" / "bot.log"

# ── Scheduler ─────────────────────────────────────────────────────────────────
SIGNAL_POLL_SECONDS  = 30    # how often to check SIGNAL_INBOX for new signals
POSITION_CHECK_HOURS = 1     # how often to check open positions for exits
MARKET_OPEN_HOUR     = 9     # ET
MARKET_OPEN_MINUTE   = 30
MARKET_CLOSE_HOUR    = 16

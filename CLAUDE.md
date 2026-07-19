# Trading Algorithm — Project Context

## What this project does

Analyzes a WhatsApp group export from a paid trading-signal service to answer three questions:

1. **Do the signals actually work?** — compute real round-trip P&L by matching buy alerts to sell alerts and fetching historical prices via yfinance.
2. **Is the track record honest?** — detect data-completeness problems: missing sells for losing trades, winner-only posting, stated-vs-actual gain discrepancies.
3. **Are entries technically justified?** — test whether buy alerts coincide with meaningful technical setups (RSI, volume, MA) or just random intraday picks.

## Data source

`_chat.txt` — WhatsApp group export (plain text, UTF-8 with BOM characters).
Format: `[M/D/YY, H:MM:SS AM/PM] ~ Sender: message text`
Chat spans Feb 2025 onward. ~7,600 lines, ~4,600 parsed messages.

## Pipeline files

| File | Purpose |
|------|---------|
| `parse_signals.py` | Step 1 — regex parser; outputs `signals_parsed.json` |
| `fetch_prices.py` | Step 2 — yfinance download for all tickers; caches to `prices/` |
| `match_trades.py` | Step 3 — FIFO buy→sell matching; outputs `trades.csv` |
| `audit.py` | Step 4a — completeness audit: missing sells, winner bias, stated vs actual |
| `technicals.py` | Step 4b — RSI/volume/SMA at each entry signal |
| `pipeline.py` | Orchestrator — runs all steps in order, prints full report |

## How to run

```bash
# Full pipeline (fetches prices on first run, cached after):
python pipeline.py

# Individual steps:
python parse_signals.py      # re-parse chat → signals_parsed.json
python fetch_prices.py       # re-fetch prices → prices/*.csv
python pipeline.py --no-fetch  # skip re-download, use cached prices
```

## Key design decisions

**Parser:**
- Only messages from the signal operator (case-insensitive sender filter) are parsed as signals.
- Buy triggers: `buy`, `grab`, `looks good/great/solid`, `$TICKER at PRICE`.
- Sell triggers: `sell [all|half]`, `exit at`, `book profit`.
- Percentage targets (e.g., "may jump 25-30%") are stripped — not treated as price targets.
- Sells without an inline ticker scan the full message for any `$TICKER` mention.

**Trade matching:**
- FIFO per ticker: buy[0] → sell[0], buy[1] → sell[1], etc.
- "Sell half" creates a 50% partial exit; the other half stays open.
- Sells with no resolvable ticker are logged but not matched.
- Open positions (buy with no sell) are marked `status=open`.

**Completeness audit — what to look for:**
- `sell_coverage_rate`: % of buy tickers that ever have a matching sell. Low rate = possible selective reporting.
- `winner_only_bias`: compare win rate of matched trades vs median gain. If the operator posts sells mostly on winners and goes quiet on losers, the open-position bucket should be significantly more negative than the closed bucket.
- `stated_vs_actual`: extract claimed gains in sell messages ("50% profit", "120% jump") and compare to calculated gain. Large systematic discrepancy = inflated claims.
- `orphan_sells`: sells posted without a preceding buy in the window — potential cherry-picked exits.

**Technical conditions:**
- 14-day RSI at signal date.
- Volume vs 20-day average at signal date.
- Price vs 20-day SMA and 50-day SMA at signal date.
- Result: each entry tagged as RSI_oversold / RSI_neutral / RSI_overbought; volume_spike / normal.

## Interpretation warnings

- Entry prices in the chat are the operator's stated price, not necessarily a fill. Real fills may differ.
- "Buy more" / "average down" messages re-enter the same ticker — treated as new independent signals.
- Options signals are excluded (different payoff structure).
- Crypto signals are excluded.
- The dataset is too short (months, not years) for statistically significant conclusions about alpha. Use findings as red-flag detection, not proof of edge.

## Deep analysis files (Phase 2)

| File | Purpose |
|------|---------|
| `market_context.py` | Fetch SPY/QQQ/IWM/VIX; tag each date with regime + VIX zone |
| `deep_analysis.py` | Unbiased 30d forward returns for every signal; condition→outcome correlations; Sharpe/Kelly/drawdown |
| `signal_filter.py` | Additive scoring model from condition weights; threshold backtest; robustness checks |

```bash
python market_context.py   # fetch index data -> market_context.csv
python deep_analysis.py    # full quant analysis -> enriched_trades.csv + console report
python signal_filter.py    # scoring model -> score_weights.json + threshold recommendations
```

Key design choice: `deep_analysis.py` uses **unbiased 30-day forward returns** for every buy signal rather than FIFO-matched closed trades. This eliminates winner-only bias from the evaluation sample.

## Trading bot (Phase 3)

```
bot/
  config.py           Central config: broker URL, risk params, thresholds
  signal_monitor.py   File-watcher for new signals (JSONL inbox); CLI injector
  scorer.py           Live technical + market context scoring using score_weights.json
  risk_manager.py     Kelly sizing, sector/portfolio heat limits, stop-loss checks
  executor.py         Alpaca market orders (paper by default; no credentials needed for paper)
  position_manager.py Persistent position state (positions.json), high-water tracking
  main.py             Main loop: Monitor -> Scorer -> Risk -> Execute -> Track
```

### Running the bot

```bash
# Paper trading (safe default — needs Alpaca account, free):
set ALPACA_API_KEY=your_key
set ALPACA_SECRET_KEY=your_secret
python -m bot.main --paper --dry-run    # score signals, print decisions, no orders
python -m bot.main --paper              # paper trading (real order simulation at Alpaca)

# Inject a signal manually while bot is running:
python -m bot.signal_monitor --inject "Buy $TSSI at 14 target 19"

# Live trading (only after paper validation):
python -m bot.main --live
```

### Signal ingestion

The bot watches `bot/signal_inbox.jsonl`. To feed signals into it automatically:
- **Option A (manual):** Run `python -m bot.signal_monitor --inject "..."` from a second terminal.
- **Option B (WhatsApp → file):** Use a phone-side automation (Tasker, Automate, Shortcuts) that copies the operator's messages to a file synced to your PC, then a small script that parses and appends to the inbox.
- **Option C (Telegram mirror):** Many WhatsApp groups have Telegram bridges. A Telegram bot can write directly to the inbox.

### Bot data flow

```
New signal text
    -> SignalMonitor (parse + universe filter: price, volume, no options)
    -> Scorer (fetch live RSI/SMA/BB/VIX/SPY regime, apply score_weights.json)
    -> score >= threshold?
         NO  -> log and skip
         YES -> RiskManager (Kelly size, sector/portfolio heat check, stop check)
                -> Executor (Alpaca market order)
                -> PositionManager (persist state to positions.json)

Every 1 hour:
    -> PositionManager.update_prices()
    -> RiskManager.check_stop() / check_time_exit()
    -> Executor.liquidate() if triggered
    -> append to trade_log.csv
```

### Risk parameters (bot/config.py)

| Parameter | Default | Notes |
|-----------|---------|-------|
| `MAX_POSITION_PCT` | 3% | Max equity per trade |
| `MAX_SECTOR_HEAT_PCT` | 15% | Max equity in one sector |
| `MAX_PORTFOLIO_HEAT` | 30% | Max total deployed equity |
| `HARD_STOP_LOSS_PCT` | -10% | Hard stop from entry |
| `TIME_EXIT_DAYS` | 30 | Force-close after N days |
| `MIN_DAILY_VOLUME` | 200k | Skip illiquid tickers |
| `KELLY_FRACTION` | 0.25 | Quarter-Kelly (conservative) |

### Robustness considerations

1. **Slippage buffer**: 1.5% for <$5 stocks, 0.5% for >$10 (built into sizing).
2. **Survivorship bias**: 18 delisted tickers in dataset — true P&L is worse than computed.
3. **Look-ahead bias eliminated**: Scorer fetches live data at signal time, not EOD.
4. **Over-fitting prevention**: Scoring model uses additive weights, not ML fit on small sample.
5. **Correlation risk**: Sector heat limit prevents piling into quantum/AI cluster on one day.
6. **Signal timing**: Signals arrive at market open when spreads are widest — use limit orders in live trading.

## Phase roadmap

| Phase | Status | What |
|-------|--------|------|
| 1 — Parse + audit | Done | Chat parser, FIFO matcher, completeness audit |
| 2 — Deep analysis | Done | 30d returns, condition correlations, scoring model |
| 3 — Bot skeleton | Done | Full bot architecture, paper trading ready |
| 4 — Paper trading | Next | Run 30–60 days paper, validate scoring model live |
| 5 — Live trading | Future | Switch to live after paper Sharpe > 0.8 sustained |

## Dependencies

```
python >= 3.10
pandas
yfinance
ta                   # technical indicators
scikit-learn         # optional: for future ML scoring
scipy                # optional: statistical tests
alpaca-trade-api     # broker integration (pip install alpaca-trade-api)
```

Install: `pip install yfinance ta pandas alpaca-trade-api scikit-learn scipy`

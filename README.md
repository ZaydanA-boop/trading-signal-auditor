# Trading Signal Auditor + Autonomous Paper Trading Bot

A quantitative pipeline that audits a paid trading signal service for statistical dishonesty, extracts a genuine edge from the signals that hold up, and deploys an autonomous paper trading bot that executes only those signals — with risk-adjusted position sizing, earnings avoidance, and real-time observability.

[![Tests](https://github.com/ZaydanA-boop/trading-signal-auditor/actions/workflows/test.yml/badge.svg)](https://github.com/ZaydanA-boop/trading-signal-auditor/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Paper Trading](https://img.shields.io/badge/trading-paper%20only-yellow)

---

## The core finding

> **48.7 percentage-point winner-only reporting gap.**
> Closed trades (where a sell was posted) showed a 90% win rate.
> Open positions with no sell posted showed only a 42% win rate.
> The service selectively announces exits on winners and goes quiet on losers —
> a systematic inflation of the apparent track record.

This gap is the motivation for everything else in this repo: if you can't trust the track record, you need to independently measure which signals actually work.

---

## Architecture

```mermaid
graph LR
    subgraph Phase1["Phase 1 — Audit"]
        A[WhatsApp Export<br/>_chat.txt] --> B[Signal Parser<br/>regex · 845 BUY · 732 SELL]
        B --> C[Price Fetcher<br/>yfinance · 280/298 tickers]
        C --> D[Trade Matcher<br/>FIFO chronological]
        D --> E[Audit Engine]
        E --> F["⚠ 48.7pp Winner Bias<br/>90% closed vs 42% open"]
    end

    subgraph Phase2["Phase 2 — Scoring Model"]
        D --> G[30d Unbiased Forward Returns<br/>all signals, not just closed]
        G --> H[Market Regime Tagger<br/>SPY · QQQ · IWM · VIX]
        H --> I[Condition → Outcome<br/>win-rate differentials]
        I --> J[Additive Scoring Model<br/>score_weights.json]
        J --> K["Threshold 1.0 → 59% win rate<br/>+13.2% mean 30d return"]
    end

    subgraph Phase3["Phase 3 — Live Bot"]
        L[Live Signal<br/>clipboard · manual] --> M[Scorer<br/>RSI · SMA · BB · VIX · regime]
        M --> N{Score ≥ 1.0?}
        N -->|No| O[Skip + Log]
        N -->|Yes| P[Risk Manager<br/>Kelly · sector heat · earnings]
        P --> Q[Executor<br/>Alpaca Paper API]
        Q --> R[Dashboard<br/>Streamlit]
    end

    J --> M
```

---

## Statistical validation of the bias

The 47.5pp gap is not a sampling artifact. Formal tests run in `stats_audit.py`:

| Test | Statistic | p-value |
|------|-----------|---------|
| Chi-square (df=1) | χ²=255.0 | 2.1×10⁻⁵⁷ |
| Fisher's exact (one-sided) | OR=9.99 | 9.4×10⁻⁶² |
| Bootstrap 95% CI on gap | — | [+42.6pp, +52.3pp] |
| Cohen's h effect size | h=1.04 | **Very large** |
| Statistical power | — | 100% |

Zero is not in the confidence interval. The result is not a sampling artifact.

---

## ML model evaluation

`ml_scorer.py` trains a XGBoost classifier on the same 8 features using **TimeSeriesSplit cross-validation** (each test fold is always future data relative to the training fold — no look-ahead):

| Model | OOS ROC-AUC |
|-------|------------|
| Naive baseline | 0.500 |
| Additive scoring model | 0.536 ± 0.025 |
| Logistic regression | 0.496 ± 0.056 |
| **XGBoost** | **0.546 ± 0.038** |

XGBoost's improvement over the additive model (+0.010) is within the noise of a 5-fold CV on 806 samples. The simpler additive model is kept. This is a deliberate choice: on small financial datasets, interpretable additive models often generalize as well as or better than complex ones.

Top XGBoost feature importances: `market_regime` (12.2%), `vs_sma50` (11.7%), `vix` (9.5%), `iwm_vs_sma20` (8.9%).

---

## Why unbiased forward returns matter

Standard backtests use FIFO-matched closed trades. In a service with winner-only reporting, this sample is heavily skewed: it only includes signals where the operator chose to post an exit. The losing trades stay open indefinitely and never appear in performance stats.

This project uses **30-day forward returns for every buy signal**, regardless of whether a sell was ever posted. This eliminates selection bias from the evaluation sample entirely.

---

## Pipeline

### Phase 1 — Parse and audit

| File | What it does |
|------|-------------|
| `parse_signals.py` | Regex parser for WhatsApp message format. Extracts ticker, price, target range, and fraction (half/all) from 7,600 lines of chat |
| `fetch_prices.py` | Downloads OHLCV history via yfinance; caches to `prices/`. 280 of 298 tickers succeeded; 18 were delisted (survivorship bias noted) |
| `match_trades.py` | FIFO buy→sell matching, strictly chronological. "Sell half" creates a 50% partial exit |
| `audit.py` | Five completeness checks: sell coverage rate, winner-only bias, stated vs actual gain comparison, orphan sell detection |

**Key audit results:**
- Sell coverage: 54% of tickers with buys ever received a sell signal
- Winner-only bias: **+48.7pp** gap (closed 90%, open 42%)
- Stated gains in sell messages averaged 2.1× the actual computed gain

### Phase 2 — Scoring model

| File | What it does |
|------|-------------|
| `market_context.py` | Fetches SPY/QQQ/IWM/VIX; tags each date with market regime (bull/bear/choppy) and VIX zone |
| `deep_analysis.py` | Computes unbiased 30d forward returns for all 845 buy signals; correlates 8 technical conditions with outcomes |
| `signal_filter.py` | Builds additive scoring model from win-rate differentials; backtests thresholds with coverage constraint |
| `stats_audit.py` | Formal statistical tests on the winner-only bias: chi-square, Fisher's exact, bootstrap CI, Cohen's h |
| `ml_scorer.py` | XGBoost + logistic regression with TimeSeriesSplit CV; compares against additive model; saves model if improvement is significant |

**Scoring model — condition weights (sample):**

| Condition | Value | Weight |
|-----------|-------|--------|
| Market regime | bull | +2.41 |
| RSI zone | oversold | +1.87 |
| Bollinger Band | at_lower | +1.54 |
| VIX zone | high | +1.32 |
| vs SMA50 | below → reversal | +0.98 |
| Market regime | choppy | −0.81 |
| RSI zone | overbought | −1.20 |

Threshold 1.0 → 22% signal coverage → **59% win rate, +13.2% mean 30d return** (vs 51% baseline on all signals)

### Phase 3 — Autonomous paper trading bot

```
bot/
  config.py           Risk parameters, file paths, thresholds
  signal_monitor.py   File-watcher on signal_inbox.jsonl; CLI injector
  clipboard_watcher.py Auto-injects signals copied from WhatsApp Desktop
  scorer.py           Live RSI/SMA/BB/VIX scoring using score_weights.json
  risk_manager.py     Kelly sizing, sector heat, earnings filter, cooldown
  executor.py         Alpaca market orders (paper by default)
  position_manager.py Persistent state in positions.json; high-water tracking
  main.py             Main loop + signal log (every signal: taken or skipped)
```

**Risk management stack:**
- Quarter-Kelly position sizing (max 3% equity per trade)
- Sector heat limit: 15% equity per sector
- Portfolio heat limit: 30% total deployed
- Hard stop: −10% from entry
- Time exit: force-close after 30 days
- Earnings filter: skip if report within 7 days (yfinance calendar)
- Cooldown: no re-entry on same ticker within 5 days

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set Alpaca paper credentials
cp .env.example .env
# edit .env with your Alpaca paper API key

# 3. Run the full analysis pipeline
python pipeline.py

# 4. Start paper trading (three terminals)
python -m bot.main --paper           # Terminal 1: bot loop
python -m bot.clipboard_watcher      # Terminal 2: signal ingestion
python -m streamlit run dashboard.py # Terminal 3: dashboard → localhost:8501

# Or launch all three at once (Windows):
start_bot.bat
```

**Inject a signal manually:**
```bash
python -m bot.signal_monitor --inject "Buy $BBAI at 8.50 target 12"
```

**Run tests:**
```bash
python -m pytest tests/ -v
```

---

## Stack

- **Data**: yfinance (OHLCV history + earnings calendar), Alpaca Markets API
- **Signals**: custom regex parser for WhatsApp export format
- **Analysis**: pandas, scipy, scikit-learn, ta (RSI, Bollinger Bands, SMA)
- **Bot**: alpaca-trade-api, pyperclip, threading
- **Dashboard**: Streamlit
- **Tests**: pytest (parser coverage, CI via GitHub Actions)

---

## Caveats

1. **Small sample**: ~4 months of signals. Findings are directional, not statistically conclusive.
2. **Survivorship bias**: 18 delisted tickers excluded. True performance is worse than computed.
3. **Paper only**: bot is wired to Alpaca paper account. Live trading requires explicit `--live` flag after sustained paper validation (target: Sharpe > 0.8 over 60 days).
4. **Earnings filter reliability**: yfinance earnings dates are sparse for small-caps; filter fails open.

---

## Roadmap

| Phase | Status |
|-------|--------|
| Parse + audit | Done |
| Deep analysis + scoring model | Done |
| Bot skeleton + paper trading | Done |
| 30–60 day paper validation | In progress |
| Live trading (Sharpe > 0.8 sustained) | Pending |

---

## Setup

```bash
# .env.example
ALPACA_API_KEY=your_paper_key
ALPACA_SECRET_KEY=your_paper_secret
ALPACA_BASE_URL=https://paper-api.alpaca.markets
```

Never commit `.env`. It is in `.gitignore`.

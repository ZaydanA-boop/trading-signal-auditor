"""
Paper Trading Dashboard — run with: streamlit run dashboard.py
Reads local bot files (signal_log.csv, trade_log.csv, positions.json)
and optionally connects to Alpaca for live portfolio value.
"""

import os
import json
import csv
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent


# ── Load .env so Alpaca credentials are available ─────────────────────────────

def _load_dotenv():
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip())

_load_dotenv()

SIGNAL_LOG = ROOT / "bot" / "signal_log.csv"
TRADE_LOG  = ROOT / "bot" / "trade_log.csv"
POSITIONS  = ROOT / "bot" / "positions.json"


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Trading Bot Dashboard",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Paper Trading Dashboard")
st.caption("Signal audit framework | Paper account")


# ── Data loaders ──────────────────────────────────────────────────────────────

def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
        return df
    except Exception:
        return pd.DataFrame()


def load_positions() -> dict:
    if not POSITIONS.exists():
        return {}
    try:
        return json.loads(POSITIONS.read_text(encoding="utf-8"))
    except Exception:
        return {}


@st.cache_data(ttl=60)
def get_alpaca_account() -> dict | None:
    try:
        import alpaca_trade_api as tradeapi
        api = tradeapi.REST(
            os.environ.get("ALPACA_API_KEY", ""),
            os.environ.get("ALPACA_SECRET_KEY", ""),
            os.environ.get("ALPACA_BASE_URL", "https://paper-api.alpaca.markets"),
            api_version="v2",
        )
        acct = api.get_account()
        return {
            "portfolio_value": float(acct.portfolio_value),
            "cash":            float(acct.cash),
            "buying_power":    float(acct.buying_power),
            "equity":          float(acct.equity),
        }
    except Exception:
        return None


# ── Header metrics ────────────────────────────────────────────────────────────

acct      = get_alpaca_account()
positions = load_positions()
df_sig    = load_csv(SIGNAL_LOG)
df_trade  = load_csv(TRADE_LOG)

col1, col2, col3, col4, col5 = st.columns(5)

if acct:
    col1.metric("Portfolio Value",  f"${acct['portfolio_value']:,.2f}")
    col2.metric("Cash",             f"${acct['cash']:,.2f}")
    col3.metric("Buying Power",     f"${acct['buying_power']:,.2f}")
else:
    col1.metric("Portfolio Value",  "—")
    col2.metric("Cash",             "—")
    col3.metric("Buying Power",     "—")

col4.metric("Open Positions", len(positions))

if not df_sig.empty and "action" in df_sig.columns:
    taken = int((df_sig["action"].str.startswith("TAKE")).sum())
    total = len(df_sig[df_sig["signal_type"] == "BUY"]) if "signal_type" in df_sig.columns else len(df_sig)
    col5.metric("Take Rate", f"{taken}/{total}" if total else "—")
else:
    col5.metric("Signals Today", "—")

st.markdown("---")


# ── Tabs ──────────────────────────────────────────────────────────────────────

tab1, tab2, tab3 = st.tabs(["Open Positions", "Signal Log", "Trade History"])


# ── Tab 1: Open Positions ─────────────────────────────────────────────────────

with tab1:
    if not positions:
        st.info("No open positions yet. Signals that pass the filter will appear here after market open.")
    else:
        rows = []
        for ticker, pos in positions.items():
            entry = pos.get("entry_price", 0)
            entry_dt = pos.get("entry_dt", "")
            days_held = ""
            if entry_dt:
                try:
                    dt = datetime.fromisoformat(entry_dt)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    days_held = (datetime.now(timezone.utc) - dt).days
                except Exception:
                    pass

            rows.append({
                "Ticker":       ticker,
                "Shares":       pos.get("shares", 0),
                "Entry Price":  f"${entry:.2f}",
                "Entry Date":   entry_dt[:10] if entry_dt else "",
                "Days Held":    days_held,
                "Sector":       pos.get("sector", "—"),
                "Score":        pos.get("score", ""),
                "Target":       f"{pos.get('target_low','')} – {pos.get('target_high','')}"
                                if pos.get("target_low") else "—",
            })

        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# ── Tab 2: Signal Log ─────────────────────────────────────────────────────────

with tab2:
    if df_sig.empty:
        st.info("No signals logged yet. The bot writes here for every BUY signal it sees — taken or skipped.")
    else:
        buy_sigs = df_sig[df_sig["signal_type"] == "BUY"].copy() if "signal_type" in df_sig.columns else df_sig.copy()

        # Summary row
        c1, c2, c3, c4 = st.columns(4)
        taken      = int(buy_sigs["action"].str.startswith("TAKE").sum()) if "action" in buy_sigs.columns else 0
        skipped    = int(buy_sigs["action"].str.startswith("SKIP").sum()) if "action" in buy_sigs.columns else 0
        risk_block = int((buy_sigs["action"] == "RISK_BLOCK").sum())      if "action" in buy_sigs.columns else 0
        total      = len(buy_sigs)
        c1.metric("Total BUY Signals", total)
        c2.metric("Taken",       taken)
        c3.metric("Skipped",     skipped)
        c4.metric("Risk Blocked", risk_block)

        # Score distribution — only show if we have scores
        if "score" in buy_sigs.columns and not buy_sigs["score"].dropna().empty:
            st.subheader("Score Distribution")
            score_data = buy_sigs[["score", "action"]].dropna(subset=["score"])
            fig_data = pd.DataFrame({
                "score": score_data["score"],
                "taken": score_data["action"].str.startswith("TAKE"),
            })
            taken_scores  = fig_data[fig_data["taken"]]["score"]
            skipped_scores = fig_data[~fig_data["taken"]]["score"]

            chart_df = pd.DataFrame({
                "Taken":   taken_scores.value_counts().sort_index(),
                "Skipped": skipped_scores.value_counts().sort_index(),
            }).fillna(0)
            if not chart_df.empty:
                st.bar_chart(chart_df)

        # Full signal table
        st.subheader("All Signals")
        display_cols = [c for c in ["dt", "ticker", "price", "action", "reason", "score",
                                     "regime", "rsi_zone", "rsi14", "vs_sma50",
                                     "vol_zone", "bb_zone"] if c in buy_sigs.columns]

        display = buy_sigs[display_cols].sort_values("dt", ascending=False) if "dt" in display_cols else buy_sigs[display_cols]

        def color_action(val):
            if str(val).startswith("TAKE"):
                return "background-color: #1a3a1a; color: #4caf50"
            if str(val).startswith("RISK"):
                return "background-color: #3a2a1a; color: #ff9800"
            return "background-color: #3a1a1a; color: #ef5350"

        try:
            styled = display.style.map(color_action, subset=["action"])
            st.dataframe(styled, width="stretch", hide_index=True)
        except Exception:
            st.dataframe(display, width="stretch", hide_index=True)

        # SELL signals in separate small table
        sell_sigs = df_sig[df_sig["signal_type"] == "SELL"] if "signal_type" in df_sig.columns else pd.DataFrame()
        if not sell_sigs.empty:
            with st.expander(f"SELL signals ({len(sell_sigs)})"):
                st.dataframe(sell_sigs, width="stretch", hide_index=True)


# ── Tab 3: Trade History ──────────────────────────────────────────────────────

with tab3:
    if df_trade.empty:
        st.info("No trade history yet. Executed orders will appear here.")
    else:
        opens      = df_trade[df_trade["event"] == "open"]      if "event" in df_trade.columns else df_trade
        closes     = df_trade[df_trade["event"] == "close"]     if "event" in df_trade.columns else pd.DataFrame()
        cancels    = df_trade[df_trade["event"] == "cancelled"] if "event" in df_trade.columns else pd.DataFrame()

        st.subheader(f"Open Orders ({len(opens)})")
        open_cols = [c for c in ["entry_dt", "ticker", "shares", "entry_price", "score", "sector", "fill_status"]
                     if c in opens.columns]
        if open_cols and not opens.empty:
            st.dataframe(opens[open_cols].sort_values("entry_dt", ascending=False)
                         if "entry_dt" in open_cols else opens[open_cols],
                         width="stretch", hide_index=True)
        elif opens.empty:
            st.info("No open orders.")

        if not cancels.empty:
            with st.expander(f"Cancelled orders ({len(cancels)})"):
                cancel_cols = [c for c in ["entry_dt", "ticker", "shares", "entry_price", "fill_status"]
                               if c in cancels.columns]
                st.dataframe(cancels[cancel_cols] if cancel_cols else cancels,
                             width="stretch", hide_index=True)

        if not closes.empty:
            st.subheader(f"Closed Trades ({len(closes)})")

            # P&L summary
            if "pnl_pct" in closes.columns:
                pnl = closes["pnl_pct"].dropna()
                c1, c2, c3 = st.columns(3)
                c1.metric("Win Rate",   f"{(pnl > 0).mean():.0%}")
                c2.metric("Avg P&L",    f"{pnl.mean():.1%}")
                c3.metric("Best / Worst", f"{pnl.max():.1%} / {pnl.min():.1%}")

                # Cumulative P&L chart
                st.subheader("Cumulative P&L")
                cum = (1 + pnl).cumprod() - 1
                st.line_chart(cum.reset_index(drop=True))

            close_cols = [c for c in ["exit_dt", "ticker", "shares", "entry_price", "exit_price",
                                       "pnl_pct", "hold_days", "exit_reason", "sector"]
                          if c in closes.columns]
            st.dataframe(closes[close_cols] if close_cols else closes,
                         width="stretch", hide_index=True)


# ── Footer ────────────────────────────────────────────────────────────────────

st.markdown("---")
left, right = st.columns([3, 1])
left.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
if right.button("Refresh"):
    st.cache_data.clear()
    st.rerun()

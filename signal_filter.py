"""
Signal scoring model and backtest.

Reads enriched_trades.csv (output of deep_analysis.py) and:
  1. Builds an evidence-based additive score from condition→outcome correlations.
  2. Back-tests different score thresholds to find the optimal filter.
  3. Outputs score_weights.json so the bot can reuse the model without re-running.

The scorer is intentionally simple (additive weights, no fitting/overfitting risk)
because the dataset is too small for ML without cross-validation being misleading.
"""

from __future__ import annotations
import sys
import json
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).parent
WEIGHTS_FILE  = ROOT / "score_weights.json"
ENRICHED_FILE = ROOT / "enriched_trades.csv"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RET_COL    = "ret_30d"
WIN_THRESH = 5.0    # consider a trade a "win" if 30d return > 5%


# ── Weight computation ────────────────────────────────────────────────────────

def compute_weights(df: pd.DataFrame) -> dict:
    """
    For each categorical condition, compute:
      weight = (condition_win_rate - overall_win_rate) / 10
    This gives a +/- score in units of ~10pp above/below baseline.
    """
    valid = df.dropna(subset=[RET_COL])
    baseline_wr = (valid[RET_COL] > WIN_THRESH).mean()

    weights: dict[str, dict] = {}
    conditions = {
        "rsi_zone":      ["oversold","neutral","overbought","unknown"],
        "vs_sma20":      ["above","below","at","unknown"],
        "vs_sma50":      ["above","below","at","unknown"],
        "vol_zone":      ["spike","elevated","normal","unknown"],
        "bb_zone":       ["at_lower","mid","at_upper","unknown"],
        "market_regime": ["bull","choppy","bear","unknown"],
        "vix_zone":      ["low","medium","high","extreme","unknown"],
        "iwm_vs_sma20":  ["above","below","at","unknown"],
    }

    for col, vals in conditions.items():
        weights[col] = {}
        for val in vals:
            sub = valid[valid[col] == val][RET_COL]
            if len(sub) < 5:
                weights[col][val] = 0.0
                continue
            wr  = (sub > WIN_THRESH).mean()
            weights[col][val] = round((wr - baseline_wr) * 10, 3)

    meta = {
        "baseline_win_rate": round(baseline_wr, 4),
        "win_threshold_pct": WIN_THRESH,
        "ret_col": RET_COL,
        "n_training": len(valid),
    }
    return {"weights": weights, "meta": meta}


def score_signal(signal: dict, weights: dict) -> float:
    """Score a single signal dict using pre-computed weights. Range roughly -5 to +5."""
    total = 0.0
    w = weights["weights"]
    for col, val_weights in w.items():
        val = str(signal.get(col, "unknown"))
        total += val_weights.get(val, 0.0)
    return round(total, 3)


# ── Threshold backtest ────────────────────────────────────────────────────────

def backtest_thresholds(df: pd.DataFrame, weights: dict) -> pd.DataFrame:
    valid = df.dropna(subset=[RET_COL]).copy()
    valid["score"] = valid.apply(lambda r: score_signal(r.to_dict(), weights), axis=1)

    rows = []
    for thresh in np.arange(-3.0, 3.1, 0.5):
        taken  = valid[valid["score"] >= thresh]
        skipped = valid[valid["score"] < thresh]
        if len(taken) == 0:
            continue
        taken_wr  = (taken[RET_COL] > WIN_THRESH).mean()
        taken_ret = taken[RET_COL].mean()
        rows.append({
            "min_score":     round(thresh, 1),
            "n_taken":       len(taken),
            "n_skipped":     len(skipped),
            "coverage_pct":  round(100 * len(taken) / len(valid), 1),
            "win_rate":      round(100 * taken_wr, 1),
            "mean_ret":      round(taken_ret, 1),
            "median_ret":    round(taken[RET_COL].median(), 1),
        })
    return pd.DataFrame(rows)


def find_optimal_threshold(bt: pd.DataFrame) -> float:
    """Maximize mean_ret while keeping coverage >= 20%."""
    eligible = bt[bt["coverage_pct"] >= 20]
    if eligible.empty:
        return 0.0
    best = eligible.loc[eligible["mean_ret"].idxmax()]
    return float(best["min_score"])


# ── Robustness checks ─────────────────────────────────────────────────────────

def slippage_analysis(df: pd.DataFrame) -> None:
    """Estimate realistic slippage impact on small-cap signals."""
    print()
    print("  SLIPPAGE & LIQUIDITY ANALYSIS")
    print("  ─────────────────────────────")
    print("  Small-cap signals (entry < $5):")
    small = df[df["entry_stated"] < 5]
    print(f"    Count: {len(small)}  ({100*len(small)/len(df):.0f}% of all signals)")
    if not small.empty and small[RET_COL].notna().sum() > 0:
        sm = small[RET_COL].dropna()
        print(f"    30d mean: {sm.mean():.1f}%  win%: {100*(sm>0).mean():.0f}%")
        # Apply 1.5% round-trip slippage estimate for micro-caps
        adjusted = sm - 1.5
        print(f"    After -1.5% slippage adj: mean={adjusted.mean():.1f}%  "
              f"win%={100*(adjusted>0).mean():.0f}%")

    print()
    print("  Large-cap / mid-cap (entry >= $10):")
    large = df[df["entry_stated"] >= 10]
    print(f"    Count: {len(large)}  ({100*len(large)/len(df):.0f}% of all signals)")
    if not large.empty and large[RET_COL].notna().sum() > 0:
        lg = large[RET_COL].dropna()
        print(f"    30d mean: {lg.mean():.1f}%  win%: {100*(lg>0).mean():.0f}%")


def correlation_risk(df: pd.DataFrame) -> None:
    """Flag high-frequency same-sector days — correlation risk."""
    print()
    print("  PORTFOLIO CORRELATION RISK")
    print("  ─────────────────────────")
    sector_day = df.groupby(["entry_date","sector"]).size().reset_index(name="count")
    high_days  = sector_day[sector_day["count"] >= 3]
    print(f"  Days with 3+ signals in same sector: {len(high_days)}")
    if not high_days.empty:
        top = high_days.sort_values("count", ascending=False).head(5)
        print("  Top cluster days:")
        print("  " + top.to_string(index=False))
    print("  NOTE: Concentrated sector bets amplify drawdowns. Apply sector heat limit.")


# ── Main ──────────────────────────────────────────────────────────────────────

def run() -> None:
    if not ENRICHED_FILE.exists():
        print("enriched_trades.csv not found. Run deep_analysis.py first.")
        return

    df = pd.read_csv(ENRICHED_FILE)
    print(f"Loaded {len(df)} signals.  Valid 30d returns: {df[RET_COL].notna().sum()}")

    sep = "=" * 70

    # 1. Compute weights
    print(f"\n{sep}\nSCORING MODEL — Condition Weights\n{sep}")
    weights = compute_weights(df)
    meta    = weights["meta"]
    print(f"  Baseline 30d win rate (>{WIN_THRESH}%): {meta['baseline_win_rate']*100:.1f}%")
    print(f"  Training sample: {meta['n_training']} signals")
    print()
    for col, val_weights in weights["weights"].items():
        best  = max(val_weights.items(), key=lambda x: x[1])
        worst = min(val_weights.items(), key=lambda x: x[1])
        print(f"  {col:20s}  best: {best[0]:12s}={best[1]:+.2f}  "
              f"worst: {worst[0]:12s}={worst[1]:+.2f}")

    # Save weights
    WEIGHTS_FILE.write_text(json.dumps(weights, indent=2))
    print(f"\n  Weights saved -> {WEIGHTS_FILE.name}")

    # 2. Score every signal
    df["score"] = df.apply(lambda r: score_signal(r.to_dict(), weights), axis=1)
    print(f"\n  Score distribution:")
    print(f"    mean={df['score'].mean():.2f}  "
          f"std={df['score'].std():.2f}  "
          f"min={df['score'].min():.1f}  "
          f"max={df['score'].max():.1f}")

    # 3. Threshold backtest
    print(f"\n{sep}\nTHRESHOLD BACKTEST (min_score filter)\n{sep}")
    bt = backtest_thresholds(df, weights)
    print("  " + bt.to_string(index=False))
    opt = find_optimal_threshold(bt)
    print(f"\n  OPTIMAL THRESHOLD (max mean_ret, coverage>=20%): {opt}")

    # Save optimal threshold into weights file
    weights["meta"]["optimal_threshold"] = opt
    WEIGHTS_FILE.write_text(json.dumps(weights, indent=2))

    # 4. Filtered vs unfiltered comparison
    print(f"\n{sep}\nFILTERED vs UNFILTERED (threshold={opt})\n{sep}")
    valid   = df.dropna(subset=[RET_COL])
    taken   = valid[valid["score"] >= opt][RET_COL]
    skipped = valid[valid["score"] < opt][RET_COL]
    print(f"  ALL signals:     n={len(valid)}  "
          f"win%={100*(valid[RET_COL]>0).mean():.0f}%  "
          f"mean={valid[RET_COL].mean():.1f}%")
    print(f"  FILTERED (take): n={len(taken)}  "
          f"win%={100*(taken>0).mean():.0f}%  "
          f"mean={taken.mean():.1f}%")
    print(f"  FILTERED (skip): n={len(skipped)}  "
          f"win%={100*(skipped>0).mean():.0f}%  "
          f"mean={skipped.mean():.1f}%")

    # 5. Robustness checks
    print(f"\n{sep}\nROBUSTNESS CHECKS\n{sep}")
    slippage_analysis(df)
    correlation_risk(df)

    print(f"\n{sep}\nBOT CONFIGURATION RECOMMENDATIONS\n{sep}")
    print(f"  Minimum score threshold : {opt}")
    print(f"  Kelly fraction (optimal): use filtered sample kelly (compute in bot)")
    print(f"  Max position size       : 2-5% of portfolio per signal")
    print(f"  Max sector heat         : 15% per sector")
    print(f"  Max portfolio heat      : 30% of capital deployed at once")
    print(f"  Slippage buffer         : -1.5% on entries < $5, -0.5% on entries >= $10")
    print(f"  Stop loss               : -10% from entry (hard stop)")
    print(f"  Time-based exit         : 30 days if no signal exit received")
    print(f"  Minimum entry volume    : > 200k shares/day avg (liquidity filter)")
    print()


if __name__ == "__main__":
    run()

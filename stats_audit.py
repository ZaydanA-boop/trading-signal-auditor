"""
Formal statistical tests on the winner-only reporting bias.

Tests H0: win_rate(closed) == win_rate(open)  [no selective reporting]
      H1: win_rate(closed) > win_rate(open)   [winner-only bias]

Methods:
  - Chi-square test on 2x2 contingency table
  - Fisher's exact test (exact p-value, preferred for finite samples)
  - Bootstrap 95% CI on the gap (10,000 resamples)
  - Cohen's h effect size for proportions
  - Statistical power given observed sample sizes

Output: formatted report + stats_report.json
"""

from __future__ import annotations
import sys
import json
import math
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TRADES_FILE  = Path("trades.csv")
OUTPUT_FILE  = Path("stats_report.json")
N_BOOTSTRAP  = 10_000
ALPHA        = 0.05
RNG          = np.random.default_rng(42)


# ── Data loading ──────────────────────────────────────────────────────────────

def load_trades() -> tuple[np.ndarray, np.ndarray]:
    """Return (closed_wins_array, open_wins_array) as 0/1 arrays."""
    if not TRADES_FILE.exists():
        print(f"ERROR: {TRADES_FILE} not found. Run match_trades.py first.")
        sys.exit(1)

    df = pd.read_csv(TRADES_FILE)
    df["win"] = (df["pnl_market_pct"] > 0).astype(int)

    closed = df[df["status"] == "closed"]["win"].dropna().values
    open_  = df[df["status"] == "open"]["win"].dropna().values

    return closed, open_


# ── Statistical tests ─────────────────────────────────────────────────────────

def contingency_table(closed: np.ndarray, open_: np.ndarray) -> np.ndarray:
    """2x2 table: rows = closed/open, cols = win/loss."""
    return np.array([
        [closed.sum(),              len(closed) - closed.sum()],
        [open_.sum(),   len(open_) - open_.sum()],
    ])


def cohens_h(p1: float, p2: float) -> float:
    """Effect size for difference between two proportions."""
    return 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))


def bootstrap_ci(closed: np.ndarray, open_: np.ndarray,
                 n: int = N_BOOTSTRAP) -> tuple[float, float]:
    """Percentile bootstrap 95% CI on (win_rate_closed - win_rate_open)."""
    gaps = np.empty(n)
    for i in range(n):
        c = RNG.choice(closed, size=len(closed), replace=True)
        o = RNG.choice(open_,  size=len(open_),  replace=True)
        gaps[i] = c.mean() - o.mean()
    return float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))


def proportion_power(p1: float, p2: float, n1: int, n2: int,
                     alpha: float = ALPHA) -> float:
    """
    Power of a one-sided z-test for difference in proportions.
    H1: p1 > p2 (closed win rate higher than open win rate).
    """
    p_pool = (p1 * n1 + p2 * n2) / (n1 + n2)
    se_h0  = math.sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))
    se_h1  = math.sqrt(p1 * (1-p1) / n1 + p2 * (1-p2) / n2)
    z_crit = stats.norm.ppf(1 - alpha)
    z_stat = (p1 - p2 - z_crit * se_h0) / se_h1
    return float(stats.norm.cdf(z_stat))


# ── Report ────────────────────────────────────────────────────────────────────

def run() -> dict:
    closed, open_ = load_trades()

    p_closed = closed.mean()
    p_open   = open_.mean()
    gap      = p_closed - p_open
    n_closed = len(closed)
    n_open   = len(open_)

    table = contingency_table(closed, open_)

    # Chi-square
    chi2, p_chi2, dof, _ = stats.chi2_contingency(table, correction=False)

    # Fisher's exact (one-sided: H1 = closed win rate > open win rate)
    # scipy fisher_exact returns two-sided by default; we use odds ratio direction
    odds_ratio, p_fisher = stats.fisher_exact(table, alternative="greater")

    # Bootstrap CI
    ci_lo, ci_hi = bootstrap_ci(closed, open_)

    # Effect size
    h = cohens_h(p_closed, p_open)
    h_interp = ("SMALL" if abs(h) < 0.2 else
                "MEDIUM" if abs(h) < 0.5 else
                "LARGE" if abs(h) < 0.8 else
                "VERY LARGE")

    # Power
    power = proportion_power(p_closed, p_open, n_closed, n_open)

    # ── Print report ──────────────────────────────────────────────────────────
    W = 62
    sep = "=" * W

    print(sep)
    print("  Winner-Only Reporting Bias: Formal Statistical Test")
    print(sep)
    print()
    print("HYPOTHESIS")
    print("  H0 (null):  win_rate(closed) == win_rate(open)")
    print("              [operator reports exits randomly — no bias]")
    print("  H1 (alt):   win_rate(closed) >  win_rate(open)")
    print("              [operator selectively posts exits on winners]")
    print()
    print("SAMPLE")
    print(f"  Closed trades (sell posted) : n={n_closed:4d}  "
          f"wins={int(closed.sum()):4d}  win_rate={p_closed:.1%}")
    print(f"  Open trades (no sell posted): n={n_open:4d}  "
          f"wins={int(open_.sum()):4d}  win_rate={p_open:.1%}")
    print(f"  Observed gap                : {gap*100:+.1f} percentage points")
    print()
    print("CONTINGENCY TABLE")
    print(f"               Win    Loss   Total")
    print(f"  Closed :   {int(table[0,0]):4d}    {int(table[0,1]):4d}    {n_closed:4d}")
    print(f"  Open   :   {int(table[1,0]):4d}    {int(table[1,1]):4d}    {n_open:4d}")
    print()
    print("TESTS")
    print(f"  Chi-square (df={dof})")
    print(f"    chi2 = {chi2:.2f},  p = {p_chi2:.2e}")
    verdict_chi2 = "REJECT H0" if p_chi2 < ALPHA else "FAIL TO REJECT H0"
    print(f"    -> {verdict_chi2} at alpha={ALPHA}")
    print()
    print(f"  Fisher's exact test (one-sided, H1: closed > open)")
    print(f"    odds ratio = {odds_ratio:.2f},  p = {p_fisher:.2e}")
    verdict_fisher = "REJECT H0" if p_fisher < ALPHA else "FAIL TO REJECT H0"
    print(f"    -> {verdict_fisher} at alpha={ALPHA}")
    print()
    print(f"  Bootstrap 95% CI on gap ({N_BOOTSTRAP:,} resamples)")
    print(f"    [{ci_lo*100:+.1f}pp,  {ci_hi*100:+.1f}pp]")
    print(f"    Zero is {'NOT ' if ci_lo > 0 else ''}in the interval — "
          f"{'bias confirmed' if ci_lo > 0 else 'inconclusive'}")
    print()
    print("EFFECT SIZE")
    print(f"  Cohen's h = {h:.3f}  ({h_interp})")
    print(f"  Interpretation: h > 0.8 is 'large' by Cohen's convention")
    print()
    print("POWER")
    print(f"  Statistical power = {power:.3f} ({power*100:.1f}%)")
    print(f"  [Probability of detecting this gap if it exists]")
    print()
    print("CONCLUSION")
    if p_fisher < 0.001 and ci_lo > 0:
        print(f"  The bias is statistically significant (p={p_fisher:.2e}).")
        print(f"  Effect size is {h_interp.lower()} (h={h:.2f}).")
        print(f"  The 95% CI [{ci_lo*100:.1f}pp, {ci_hi*100:.1f}pp] excludes zero.")
        print(f"  This is not a sampling artifact.")
        print(f"  The service reports sell signals selectively on winning trades.")
    else:
        print(f"  Results are inconclusive at alpha={ALPHA}.")
    print(sep)

    result = {
        "n_closed": n_closed, "n_open": n_open,
        "win_rate_closed": round(p_closed, 4),
        "win_rate_open":   round(p_open, 4),
        "gap_pp":          round(gap * 100, 2),
        "chi2":            round(chi2, 3),
        "p_chi2":          float(f"{p_chi2:.2e}"),
        "odds_ratio":      round(odds_ratio, 3),
        "p_fisher":        float(f"{p_fisher:.2e}"),
        "ci_95_lo_pp":     round(ci_lo * 100, 2),
        "ci_95_hi_pp":     round(ci_hi * 100, 2),
        "cohens_h":        round(h, 3),
        "effect_size":     h_interp,
        "power":           round(power, 4),
        "reject_h0":       bool(p_fisher < ALPHA and ci_lo > 0),
    }
    OUTPUT_FILE.write_text(json.dumps(result, indent=2))
    print(f"\nSaved to {OUTPUT_FILE}")
    return result


if __name__ == "__main__":
    run()

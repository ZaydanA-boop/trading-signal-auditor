"""
ML signal classifier with time-series cross-validation.

Trains a XGBoost classifier on the same 8 technical/regime features used by
the additive scoring model, evaluated with TimeSeriesSplit so test folds are
always future data relative to training folds (no look-ahead).

Compares three approaches:
  1. Naive baseline      — always predict majority class
  2. Additive model      — current score_weights.json lookup table
  3. Logistic regression — linear ML baseline
  4. XGBoost             — gradient boosted trees

Decision rule: update score_weights.json only if XGBoost OOS AUC beats the
additive model by >= MIN_AUC_IMPROVEMENT. Otherwise keep the simpler model.

Output: ml_report.json, ml_model.pkl (if XGBoost wins)
"""

from __future__ import annotations
import sys
import json
import pickle
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection  import TimeSeriesSplit, cross_val_score
from sklearn.linear_model     import LogisticRegression
from sklearn.preprocessing    import OrdinalEncoder
from sklearn.impute           import SimpleImputer
from sklearn.pipeline         import Pipeline
from sklearn.metrics          import roc_auc_score, accuracy_score
from sklearn.dummy            import DummyClassifier
import xgboost as xgb

warnings.filterwarnings("ignore", category=UserWarning)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ENRICHED_FILE      = Path("enriched_trades.csv")
SCORE_WEIGHTS_FILE = Path("score_weights.json")
MODEL_FILE         = Path("ml_model.pkl")
REPORT_FILE        = Path("ml_report.json")

N_SPLITS           = 5
MIN_AUC_IMPROVEMENT = 0.03   # XGBoost must beat additive by this margin to replace it

CAT_FEATURES = [
    "rsi_zone", "vs_sma20", "vs_sma50", "vol_zone",
    "bb_zone", "market_regime", "vix_zone", "iwm_vs_sma20",
]
NUM_FEATURES = ["rsi14", "vol_ratio", "vix", "breadth_score"]
ALL_FEATURES = CAT_FEATURES + NUM_FEATURES

# Ordinal encoding orders (unknown -> NaN for XGBoost to handle natively)
CAT_ORDERS = {
    "rsi_zone":      ["oversold", "neutral", "overbought"],
    "vs_sma20":      ["below", "at", "above"],
    "vs_sma50":      ["below", "at", "above"],
    "vol_zone":      ["normal", "elevated", "spike"],
    "bb_zone":       ["at_lower", "mid", "at_upper"],
    "market_regime": ["bear", "choppy", "bull"],
    "vix_zone":      ["low", "medium", "high", "extreme"],
    "iwm_vs_sma20":  ["below", "at", "above"],
}


# ── Data preparation ──────────────────────────────────────────────────────────

def load_data() -> tuple[pd.DataFrame, np.ndarray]:
    if not ENRICHED_FILE.exists():
        print(f"ERROR: {ENRICHED_FILE} not found. Run deep_analysis.py first.")
        sys.exit(1)

    df = pd.read_csv(ENRICHED_FILE, parse_dates=["entry_dt"])
    df = df.dropna(subset=["ret_30d"]).sort_values("entry_dt").reset_index(drop=True)

    y = (df["ret_30d"] > 0).astype(int).values
    return df, y


def encode_features(df: pd.DataFrame) -> np.ndarray:
    """Ordinal-encode categoricals; 'unknown' -> NaN (XGBoost handles natively)."""
    X = df[ALL_FEATURES].copy()

    for col, order in CAT_ORDERS.items():
        mapping = {v: i for i, v in enumerate(order)}
        X[col] = X[col].map(mapping)   # unknown -> NaN

    return X.values.astype(float)


def additive_scores(df: pd.DataFrame) -> np.ndarray:
    """Compute score from score_weights.json for comparison."""
    if not SCORE_WEIGHTS_FILE.exists():
        return np.zeros(len(df))

    weights = json.loads(SCORE_WEIGHTS_FILE.read_text()).get("weights", {})
    scores  = np.zeros(len(df))

    for col in CAT_FEATURES:
        for i, val in enumerate(df[col].fillna("unknown")):
            scores[i] += weights.get(col, {}).get(str(val), 0.0)

    return scores


# ── CV evaluation ─────────────────────────────────────────────────────────────

def cv_auc(model, X: np.ndarray, y: np.ndarray,
           tscv: TimeSeriesSplit) -> tuple[float, float]:
    """Return (mean_auc, std_auc) across folds."""
    aucs = []
    for train_idx, test_idx in tscv.split(X):
        model.fit(X[train_idx], y[train_idx])
        proba = model.predict_proba(X[test_idx])[:, 1]
        aucs.append(roc_auc_score(y[test_idx], proba))
    return float(np.mean(aucs)), float(np.std(aucs))


def additive_auc(scores: np.ndarray, y: np.ndarray,
                 tscv: TimeSeriesSplit) -> tuple[float, float]:
    """AUC for the additive model — scores are precomputed, no fitting."""
    aucs = []
    for _, test_idx in tscv.split(scores):
        aucs.append(roc_auc_score(y[test_idx], scores[test_idx]))
    return float(np.mean(aucs)), float(np.std(aucs))


# ── Models ────────────────────────────────────────────────────────────────────

def make_xgb() -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators   = 200,
        max_depth      = 3,        # shallow — prevents overfit on small sample
        learning_rate  = 0.05,
        subsample      = 0.8,
        colsample_bytree = 0.8,
        min_child_weight = 5,      # require 5+ samples per leaf
        eval_metric    = "auc",
        use_label_encoder = False,
        verbosity      = 0,
        random_state   = 42,
        enable_categorical = False,
    )


def make_lr() -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("lr",     LogisticRegression(max_iter=500, C=0.1, random_state=42)),
    ])


# ── Feature importance ────────────────────────────────────────────────────────

def top_features(model: xgb.XGBClassifier, n: int = 8) -> list[tuple[str, float]]:
    imp  = model.feature_importances_
    idx  = np.argsort(imp)[::-1][:n]
    return [(ALL_FEATURES[i], round(float(imp[i]), 4)) for i in idx]


# ── Threshold backtest (mirroring signal_filter.py) ──────────────────────────

def threshold_stats(proba: np.ndarray, y: np.ndarray,
                    pct: float = 0.22) -> dict:
    """Stats for top-pct% signals by predicted probability."""
    k      = max(1, int(len(proba) * pct))
    top_k  = np.argsort(proba)[::-1][:k]
    win_r  = y[top_k].mean()
    mean_r  = None   # we don't have ret_30d here directly — computed in run()
    return {"coverage": round(pct, 3), "n": k, "win_rate": round(float(win_r), 4)}


# ── Main ──────────────────────────────────────────────────────────────────────

def run() -> dict:
    df, y = load_data()
    X     = encode_features(df)
    add_s = additive_scores(df)

    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    n    = len(y)
    baseline_win = y.mean()

    W = 62
    sep = "=" * W
    print(sep)
    print("  ML Signal Classifier — Time-Series Cross-Validation")
    print(sep)
    print()
    print(f"Dataset   : {n} signals with valid 30d returns")
    print(f"Target    : ret_30d > 0  (win/loss)")
    print(f"Baseline  : {baseline_win:.1%} win rate (predict-all-win)")
    print(f"CV method : TimeSeriesSplit ({N_SPLITS} folds)")
    print(f"            Each test fold is strictly future of training fold")
    print()

    results: dict[str, dict] = {}

    # ── 1. Naive baseline ────────────────────────────────────────────────────
    dummy = DummyClassifier(strategy="most_frequent", random_state=42)
    d_auc, d_std = cv_auc(dummy, X, y, tscv)
    results["naive_baseline"] = {"auc": d_auc, "std": d_std}
    print(f"[1] Naive baseline (predict majority class)")
    print(f"    OOS AUC : {d_auc:.3f} +/- {d_std:.3f}")
    print()

    # ── 2. Additive scoring model (current) ──────────────────────────────────
    add_auc, add_std = additive_auc(add_s, y, tscv)
    results["additive_model"] = {"auc": add_auc, "std": add_std}
    print(f"[2] Additive scoring model  (current score_weights.json)")
    print(f"    OOS AUC : {add_auc:.3f} +/- {add_std:.3f}")
    print()

    # ── 3. Logistic regression ────────────────────────────────────────────────
    lr = make_lr()
    lr_auc, lr_std = cv_auc(lr, X, y, tscv)
    results["logistic_regression"] = {"auc": lr_auc, "std": lr_std}
    print(f"[3] Logistic regression")
    print(f"    OOS AUC : {lr_auc:.3f} +/- {lr_std:.3f}")
    print()

    # ── 4. XGBoost ────────────────────────────────────────────────────────────
    xgb_model = make_xgb()
    fold_aucs  = []
    fold_probas = np.zeros(n)
    fold_ys     = np.zeros(n, dtype=int)

    for train_idx, test_idx in tscv.split(X):
        xgb_model.fit(X[train_idx], y[train_idx])
        proba = xgb_model.predict_proba(X[test_idx])[:, 1]
        fold_aucs.append(roc_auc_score(y[test_idx], proba))
        fold_probas[test_idx] = proba
        fold_ys[test_idx]     = y[test_idx]

    xgb_auc = float(np.mean(fold_aucs))
    xgb_std = float(np.std(fold_aucs))
    results["xgboost"] = {"auc": xgb_auc, "std": xgb_std}

    print(f"[4] XGBoost  (max_depth=3, min_child_weight=5)")
    print(f"    OOS AUC : {xgb_auc:.3f} +/- {xgb_std:.3f}")
    print()

    # Train final XGBoost on all data for feature importances
    xgb_final = make_xgb()
    xgb_final.fit(X, y)
    feats = top_features(xgb_final)

    print("    Feature importances (trained on full dataset):")
    for fname, fimp in feats:
        bar = "#" * int(fimp * 40)
        print(f"      {fname:<20s} {fimp:.3f}  {bar}")
    print()

    # ── Coverage-matched comparison ───────────────────────────────────────────
    # Compare top-22% of signals by XGBoost probability vs additive score
    valid_mask = fold_ys != 0   # folds that were actually scored
    # use all CV-covered rows
    cv_start = list(tscv.split(X))[0][1][0]  # first test index
    cv_probas = fold_probas[cv_start:]
    cv_y      = y[cv_start:]
    cv_add    = add_s[cv_start:]

    def top_pct_stats(scores, targets, pct=0.22):
        k      = max(1, int(len(scores) * pct))
        top_k  = np.argsort(scores)[::-1][:k]
        return {"n": k, "win_rate": round(float(targets[top_k].mean()), 4)}

    xgb_top = top_pct_stats(cv_probas, cv_y)
    add_top = top_pct_stats(cv_add, cv_y)

    print("COVERAGE-MATCHED COMPARISON  (top 22% of signals)")
    print(f"  Additive model  : n={add_top['n']:3d}  win_rate={add_top['win_rate']:.1%}")
    print(f"  XGBoost         : n={xgb_top['n']:3d}  win_rate={xgb_top['win_rate']:.1%}")
    print()

    # ── Decision ──────────────────────────────────────────────────────────────
    improvement = xgb_auc - add_auc
    print(sep)
    print("DECISION")
    print(f"  XGBoost AUC   : {xgb_auc:.3f}")
    print(f"  Additive AUC  : {add_auc:.3f}")
    print(f"  Improvement   : {improvement:+.3f}  (threshold: +{MIN_AUC_IMPROVEMENT:.2f})")
    print()

    switch = improvement >= MIN_AUC_IMPROVEMENT

    if switch:
        # Save model
        with open(MODEL_FILE, "wb") as f:
            pickle.dump(xgb_final, f)
        print(f"  -> SWITCHING to XGBoost. Model saved to {MODEL_FILE}.")
        print(f"     Update bot/scorer.py to load ml_model.pkl for live scoring.")
    else:
        print(f"  -> KEEPING additive model.")
        print(f"     Improvement ({improvement:+.3f}) is below threshold ({MIN_AUC_IMPROVEMENT:.2f}).")
        print(f"     On a {n}-signal dataset, XGBoost's edge is within noise.")
        print(f"     Re-evaluate after 60+ days of live paper trading data.")

    print()
    print("INTERPRETATION")
    print(f"  AUC of 0.5 = random; 1.0 = perfect.")
    print(f"  An AUC of {xgb_auc:.3f} means the model correctly ranks a random")
    print(f"  winner above a random loser {xgb_auc:.1%} of the time.")
    print(f"  With {n} samples and {N_SPLITS}-fold time-series CV, uncertainty")
    print(f"  is ~+/-{xgb_std:.3f} — interpret model comparisons cautiously.")
    print(sep)

    report = {
        "n_signals":    n,
        "baseline_win": round(baseline_win, 4),
        "n_folds":      N_SPLITS,
        "models":       results,
        "improvement_vs_additive": round(improvement, 4),
        "switched_to_xgboost":     switch,
        "top_features":            feats,
        "coverage_22pct": {
            "additive": add_top,
            "xgboost":  xgb_top,
        },
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2))
    print(f"\nSaved to {REPORT_FILE}")
    return report


if __name__ == "__main__":
    run()

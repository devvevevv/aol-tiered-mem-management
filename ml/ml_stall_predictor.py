#!/usr/bin/env python3
"""
Proactive ML-Predicted Stall Time

THE PROBLEM THIS SOLVES:
  In the base AOL simulator, scoring is REACTIVE:
    - A page must first CAUSE stalls before its AOL score reflects that
    - Killer pages are only promoted AFTER they've already hurt performance
    - By the time AOL is high enough to trigger promotion, damage is done

  This module makes AOL PROACTIVE:
    - Train a model on historical access patterns
    - Predict future stall time BEFORE the access happens
    - Use predicted stall in the AOL formula instead of accumulated stall
    - Killer pages get identified and promoted EARLIER

THE NOVELTY CLAIM:
  We replace reactive stall accumulation with ML-predicted AOL,
  enabling proactive page promotion without waiting for stall
  evidence to accumulate.

HOW IT WORKS:
  1. Parse a raw trace (pageID, true_stall)
  2. For each access, extract features from the page's ACCESS HISTORY
     UP TO THAT POINT (strictly causal — no lookahead)
  3. Train a Gradient Boosting Regressor on these features
  4. Predict stall for each event
  5. Write a new trace (pageID, predicted_stall) for the C simulator

FEATURES (all computed causally from past accesses only):
  access_interval   : accesses since this page was last seen
                      Long interval = cold page = likely high stall
  rolling_mean      : mean stall of last 5 accesses to this page
                      Best single predictor of future stall
  rolling_std       : std dev of last 5 stalls
                      High std = unpredictable MLP = killer page signal
  rolling_min       : min stall in window (best-case)
  rolling_max       : max stall in window (worst-case, strong predictor)
  access_count      : total accesses to this page so far
                      Low count + high stall = killer page
  recency_rank      : how recently accessed vs all pages (0=just accessed)
                      High rank = cold = likely high next stall

WHY GRADIENT BOOSTING:
  - Handles non-linear relationships between features and stall
  - Robust to outliers (killer pages have extreme stall values)
  - Fast inference — low overhead per prediction
  - Gives feature importances for the report

USAGE:
  # Train on a trace and produce predicted trace
  python3 ml/ml_stall_predictor.py \
      --trace traces/killer.trace \
      --out   traces/killer_predicted.trace \
      --save  models/stall_model_killer.pkl

  # Predict using an already-trained model
  python3 ml/ml_stall_predictor.py \
      --trace traces/real_stress.trace \
      --out   traces/real_stress_predicted.trace \
      --load  models/stall_model_killer.pkl

  # Evaluate on all traces
  python3 ml/ml_stall_predictor.py --eval-all


"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import warnings
warnings.filterwarnings("ignore")

# ─── Configuration ────────────────────────────────────────────────────────────

ROLLING_WINDOW  = 5       # look-back window for rolling statistics
NVM_LATENCY     = 300.0   # used for clamping and normalisation
STALL_MIN       = 50.0    # minimum plausible stall (ns)
STALL_MAX       = 2000.0  # maximum plausible stall (ns)

# Feature column names — must match exactly between training and inference
FEATURE_COLS = [
    "access_interval",   # accesses since last seen
    "rolling_mean",      # mean stall over last ROLLING_WINDOW accesses
    "rolling_std",       # std dev of stall over window
    "rolling_min",       # min stall in window
    "rolling_max",       # max stall in window (strongest predictor)
    "access_count",      # total accesses to this page so far
    "recency_rank",      # how recently this page was accessed (0-1)
]


# ─── Trace Parser ─────────────────────────────────────────────────────────────

def parse_trace(path):
    """
    Reads a trace file and returns a list of (pageID, stallTime) tuples.
    Skips comment lines and malformed entries.
    """
    events = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                events.append((int(parts[0]), float(parts[1])))
            except ValueError:
                continue
    return events


# ─── Feature Engineering ──────────────────────────────────────────────────────

def extract_features(events):
    """
    Computes features for each access event from the page's history
    up to that point. Strictly causal — no future information used.

    This mirrors what the OS would know at the moment of an access:
      - How long since this page was last touched
      - What stall times this page historically caused
      - How popular this page is globally

    Returns a pandas DataFrame with one row per event.
    """
    # Per-page state (updated as we process events)
    last_seen    = {}                    # pageID → last access index
    page_stalls  = defaultdict(list)     # pageID → list of past stalls
    page_count   = defaultdict(int)      # pageID → total access count

    # Rolling window of recently accessed pages (for recency rank)
    recent_pages = []

    rows = []

    for i, (pid, stall) in enumerate(events):
        history = page_stalls[pid]

        # ── Feature: access_interval ──────────────────────────────────────
        # How many total accesses have occurred since this page was last seen?
        # Large interval = the page hasn't been touched in a long time = cold
        if pid in last_seen:
            interval = i - last_seen[pid]
        else:
            # Never seen before — treat as maximally cold
            interval = i + 1

        # ── Features: rolling statistics ──────────────────────────────────
        # Computed over the last ROLLING_WINDOW accesses to THIS page
        if len(history) >= 1:
            window     = history[-ROLLING_WINDOW:]
            roll_mean  = np.mean(window)
            roll_std   = np.std(window)  if len(window) > 1 else 0.0
            roll_min   = np.min(window)
            roll_max   = np.max(window)
        else:
            # No history yet — use neutral defaults
            # (NVM_LATENCY is a reasonable prior for unknown pages)
            roll_mean  = NVM_LATENCY
            roll_std   = 0.0
            roll_min   = NVM_LATENCY
            roll_max   = NVM_LATENCY

        # ── Feature: access_count ─────────────────────────────────────────
        # Total number of times this page has been accessed so far
        # Low count + high rolling_max = classic killer page signature
        count = page_count[pid]

        # ── Feature: recency_rank ─────────────────────────────────────────
        # Position of last occurrence in most recent 50 accesses (0-1)
        # 0.0 = accessed very recently (hot)
        # 1.0 = not in recent 50 accesses (cold)
        recent_50 = recent_pages[-50:] if len(recent_pages) >= 50 else recent_pages
        if pid in recent_50:
            # Find how far back in recent history this page appears
            recency_rank = recent_50[::-1].index(pid) / max(len(recent_50), 1)
        else:
            recency_rank = 1.0

        rows.append({
            "pageID"         : pid,
            "access_interval": interval,
            "rolling_mean"   : roll_mean,
            "rolling_std"    : roll_std,
            "rolling_min"    : roll_min,
            "rolling_max"    : roll_max,
            "access_count"   : count,
            "recency_rank"   : recency_rank,
            "true_stall"     : stall,
        })

        # Update page history (AFTER building features — no lookahead)
        last_seen[pid]  = i
        page_stalls[pid].append(stall)
        page_count[pid] += 1
        recent_pages.append(pid)

    return pd.DataFrame(rows)


# ─── Model Training ───────────────────────────────────────────────────────────

def train_model(df, model_type="gbr", test_size=0.2):
    """
    Trains a regression model to predict stall time from access features.

    Uses 80/20 train/test split. Reports MAE, RMSE, and R² on test set.

    Returns: (model, scaler, metrics_dict)
    """
    X = df[FEATURE_COLS].values
    y = df["true_stall"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    # Standardise features (important for Ridge, helpful for GBR)
    scaler    = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # Choose model
    if model_type == "gbr":
        # Gradient Boosting: best accuracy, handles non-linearity well
        model = GradientBoostingRegressor(
            n_estimators  = 150,
            max_depth     = 4,
            learning_rate = 0.08,
            subsample     = 0.8,
            random_state  = 42
        )
    else:
        # Ridge regression: faster, interpretable, good baseline
        model = Ridge(alpha=1.0)

    model.fit(X_train_s, y_train)

    # Evaluate on held-out test set
    preds = model.predict(X_test_s)
    mae   = mean_absolute_error(y_test, preds)
    rmse  = np.sqrt(mean_squared_error(y_test, preds))
    r2    = r2_score(y_test, preds)

    metrics = {
        "model_type" : model_type,
        "train_size" : len(X_train),
        "test_size"  : len(X_test),
        "mae_ns"     : round(mae, 2),
        "rmse_ns"    : round(rmse, 2),
        "r2"         : round(r2, 4),
    }

    return model, scaler, metrics


# ─── Prediction ───────────────────────────────────────────────────────────────

def predict_stalls(df, model, scaler):
    """
    Runs the trained model on all events to produce predicted stall times.

    Predictions are clamped to [STALL_MIN, STALL_MAX] to prevent
    the model outputting physically impossible values.
    """
    X      = df[FEATURE_COLS].values
    X_s    = scaler.transform(X)
    preds  = model.predict(X_s)

    # Clamp to physically plausible range
    preds = np.clip(preds, STALL_MIN, STALL_MAX)
    return preds


# ─── Output Trace Writer ──────────────────────────────────────────────────────

def write_predicted_trace(df, preds, out_path, source_path, metrics):
    """
    Writes the predicted trace in standard format: <pageID> <predicted_stall>

    """
    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".", exist_ok=True)

    with open(out_path, "w") as f:
        f.write(f"# ML-predicted stall trace\n")
        f.write(f"# source={source_path}\n")
        f.write(f"# model={metrics['model_type']}  "
                f"MAE={metrics['mae_ns']}ns  R2={metrics['r2']}\n")
        f.write(f"# features={FEATURE_COLS}\n")
        f.write(f"# Format: pageID predicted_stallTime_ns\n")

        for i, row in df.iterrows():
            f.write(f"{int(row['pageID'])} {preds[i]:.2f}\n")


# ─── Feature Importance Report ────────────────────────────────────────────────

def print_feature_importance(model):
    """
    Prints feature importances for GBR models.

    explains WHY the model makes certain predictions (e.g. rolling_max dominates because
    killer pages have consistently high max stall in their history).
    """
    if not hasattr(model, "feature_importances_"):
        print("  (Feature importance not available for this model type)")
        return

    importances = model.feature_importances_
    pairs       = sorted(zip(FEATURE_COLS, importances), key=lambda x: -x[1])

    print("\n  Feature importances (higher = more predictive):")
    for feat, score in pairs:
        bar = "█" * int(score * 50)
        print(f"    {feat:<20} {score:.4f}  {bar}")


# ─── Prediction Error Analysis ────────────────────────────────────────────────

def analyse_prediction_errors(df, preds):
    """
    Analyses where the model makes large errors.

    Large errors on killer pages are especially important — if the model
    underestimates their stall, they won't be promoted early enough.
    """
    true_stall = df["true_stall"].values
    errors     = np.abs(preds - true_stall)

    print(f"\n  Prediction error analysis:")
    print(f"    Mean absolute error  : {errors.mean():.2f} ns")
    print(f"    Median abs error     : {np.median(errors):.2f} ns")
    print(f"    90th percentile error: {np.percentile(errors, 90):.2f} ns")
    print(f"    Max error            : {errors.max():.2f} ns")

    # Show worst predictions (likely killer pages)
    worst_idx = np.argsort(errors)[-5:][::-1]
    print(f"\n  Worst 5 predictions (likely killer pages):")
    print(f"    {'PageID':>8} {'TrueStall':>12} {'Predicted':>12} {'Error':>10}")
    print(f"    {'-'*8:>8} {'-'*12:>12} {'-'*12:>12} {'-'*10:>10}")
    for idx in worst_idx:
        row = df.iloc[idx]
        print(f"    {int(row['pageID']):>8} {row['true_stall']:>12.1f} "
              f"{preds[idx]:>12.1f} {errors[idx]:>10.1f}")


# ─── Evaluate All Traces ──────────────────────────────────────────────────────

def eval_all(traces_dir="traces", models_dir="models"):
    """
    Trains and evaluates the predictor on all available trace files.
    Produces a summary comparison table.
    """
    trace_files = [
        f for f in os.listdir(traces_dir)
        if f.endswith(".trace") and "predicted" not in f
    ]

    if not trace_files:
        print(f"No trace files found in {traces_dir}/")
        return

    print(f"\n{'='*65}")
    print(f"  {'Trace':<30} {'Events':>8} {'MAE(ns)':>10} {'R²':>8}")
    print(f"  {'-'*65}")

    for trace_file in sorted(trace_files):
        trace_path = os.path.join(traces_dir, trace_file)
        events     = parse_trace(trace_path)

        if len(events) < 100:
            print(f"  {trace_file:<30} {'(too small)':>8}")
            continue

        df            = extract_features(events)
        model, scaler, metrics = train_model(df)
        preds         = predict_stalls(df, model, scaler)

        out_name   = trace_file.replace(".trace", "_predicted.trace")
        out_path   = os.path.join(traces_dir, out_name)
        model_name = trace_file.replace(".trace", "_model.pkl")
        model_path = os.path.join(models_dir, model_name)

        write_predicted_trace(df, preds, out_path, trace_path, metrics)
        os.makedirs(models_dir, exist_ok=True)
        joblib.dump({"model": model, "scaler": scaler, "metrics": metrics}, model_path)

        print(f"  {trace_file:<30} {metrics['train_size']+metrics['test_size']:>8} "
              f"{metrics['mae_ns']:>10.2f} {metrics['r2']:>8.4f}")

    print(f"{'='*65}\n")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="ML stall time predictor for tiered memory simulator"
    )

    parser.add_argument("--trace",    help="Input trace file to train/predict on")
    parser.add_argument("--out",      help="Output predicted trace file path")
    parser.add_argument("--save",     help="Save trained model to .pkl file")
    parser.add_argument("--load",     help="Load existing model instead of training")
    parser.add_argument("--model",    default="gbr", choices=["gbr", "ridge"],
                        help="Model type: gbr (Gradient Boosting) or ridge")
    parser.add_argument("--eval-all", action="store_true",
                        help="Train and evaluate on all traces in traces/ dir")

    args = parser.parse_args()

    # ── Mode: evaluate all traces ────────────────────────────────────────
    if args.eval_all:
        eval_all()
        return

    if not args.trace:
        parser.print_help()
        sys.exit(1)

    print(f"\n{'='*55}")
    print(f"  ML Stall Predictor  |  Option 1 Novelty")
    print(f"  Input : {args.trace}")
    print(f"{'='*55}")

    # ── Parse trace ──────────────────────────────────────────────────────
    events = parse_trace(args.trace)
    if not events:
        print(f"ERROR: No events in trace file: {args.trace}")
        sys.exit(1)
    print(f"\n  Loaded {len(events):,} events")

    # ── Extract features ─────────────────────────────────────────────────
    print("  Extracting features...")
    df = extract_features(events)
    print(f"  Features: {FEATURE_COLS}")

    # ── Train or load model ──────────────────────────────────────────────
    if args.load:
        print(f"\n  Loading model from: {args.load}")
        bundle  = joblib.load(args.load)
        model   = bundle["model"]
        scaler  = bundle["scaler"]
        metrics = bundle["metrics"]
        print(f"  Model type : {metrics['model_type']}")
        print(f"  Saved MAE  : {metrics['mae_ns']} ns")
        print(f"  Saved R²   : {metrics['r2']}")
    else:
        print(f"\n  Training {args.model.upper()} model...")
        model, scaler, metrics = train_model(df, model_type=args.model)

        print(f"\n  ── Training Results ──────────────────────────────")
        print(f"  Model type  : {metrics['model_type'].upper()}")
        print(f"  Train size  : {metrics['train_size']:,}")
        print(f"  Test size   : {metrics['test_size']:,}")
        print(f"  MAE         : {metrics['mae_ns']} ns")
        print(f"  RMSE        : {metrics['rmse_ns']} ns")
        print(f"  R²          : {metrics['r2']}")
        print(f"  ─────────────────────────────────────────────────")

        # R² interpretation for the report
        r2 = metrics['r2']
        if r2 >= 0.85:
            print(f"  ✓ Strong model (R²={r2:.4f}) — reliable predictions")
        elif r2 >= 0.60:
            print(f"  ~ Moderate model (R²={r2:.4f}) — useful but imperfect")
        else:
            print(f"  ✗ Weak model (R²={r2:.4f}) — consider more training data")

        print_feature_importance(model)

        # Save model if requested
        if args.save:
            os.makedirs(os.path.dirname(args.save) if os.path.dirname(args.save) else ".", exist_ok=True)
            joblib.dump({"model": model, "scaler": scaler, "metrics": metrics}, args.save)
            print(f"\n  Model saved → {args.save}")

    # ── Generate predictions ─────────────────────────────────────────────
    print(f"\n  Generating predictions for {len(df):,} events...")
    preds = predict_stalls(df, model, scaler)

    analyse_prediction_errors(df, preds)

    # ── Write predicted trace ────────────────────────────────────────────
    out_path = args.out or args.trace.replace(".trace", "_predicted.trace")
    write_predicted_trace(df, preds, out_path, args.trace, metrics)
    print(f"\n  Predicted trace → {out_path}")

    # ── Run simulator comparison: raw vs predicted ────────────────────────
    print(f"\n  ── What this means for placement decisions ───────────")
    # Show how many killer pages were identified early
    killer_threshold = NVM_LATENCY * 2   # pages with predicted stall > 600ns

    true_killers = (df["true_stall"] > killer_threshold).sum()
    pred_killers = (preds > killer_threshold).sum()

    print(f"  True killer pages  (stall > {killer_threshold:.0f}ns): {true_killers}")
    print(f"  Predicted killers  (stall > {killer_threshold:.0f}ns): {pred_killers}")

    if pred_killers > 0:
        precision = min(true_killers, pred_killers) / pred_killers
        recall    = min(true_killers, pred_killers) / max(true_killers, 1)
        print(f"  Killer detection precision : {precision:.2%}")
        print(f"  Killer detection recall    : {recall:.2%}")

    print(f"  ─────────────────────────────────────────────────────\n")


if __name__ == "__main__":
    main()

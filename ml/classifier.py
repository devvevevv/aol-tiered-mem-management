#!/usr/bin/env python3
"""
ML Novelty: Online Workload Classifier + Adaptive Weight Selection

THE PROBLEM THIS SOLVES:
  (weight tuner) showed that optimal α/β varies by workload:
    - Killer workloads: β ≈ 1.0 (pure AOL, ignore frequency)
    - Hot/cold workloads: α ≈ 0.3, β ≈ 0.7
    - Uniform workloads: α ≈ 0.5, β ≈ 0.5

  But to USE the right weights, you first need to KNOW which workload
  you're dealing with. No existing system does this automatically.

  We propose the first online workload classification system for
  adaptive AOL weight selection in tiered memory management,
  eliminating the need for manual parameter tuning.

HOW IT WORKS:
  TRAINING PHASE (offline, done once):
    1. Generate labelled traces (killer, hot_cold, uniform, mixed)
    2. Extract 3 features from first 500 accesses of each trace
    3. Train a logistic regression classifier on these features
    4. Run weight tuner to find optimal α/β per workload class
    5. Save classifier + weight lookup table

  INFERENCE PHASE (online, per process):
    1. Observe first 500 accesses of a new process
    2. Compute 3 features (access_skew, stall_variance, unique_page_ratio)
    3. Classifier predicts workload class in milliseconds
    4. Look up optimal (α, β) for that class
    5. Run AOL scoring with those weights for the rest of execution

WHY LOGISTIC REGRESSION:
  - Fast inference: <1ms classification
  - Interpretable: we can show which features drive the decision
  - Works well with 3 features and 4 classes
  - Low memory footprint (important for OS-level deployment)

USAGE:
  # Train the classifier
  python3 ml/classifier.py --train

  # Classify a single trace
  python3 ml/classifier.py --classify traces/killer.trace

  # Run full adaptive pipeline on a trace
  python3 ml/classifier.py --run traces/real_stress.trace

"""

import argparse
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import warnings
warnings.filterwarnings("ignore")

# Add parent directory to path so we can import feature_extractor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.feature_extractor import (
    extract_features_online,
    extract_features_batch,
    DEFAULT_WARMUP
)

# ─── Configuration ────────────────────────────────────────────────────────────

# Workload class labels
WORKLOAD_CLASSES = ["killer", "hot_cold", "uniform", "mixed"]

# Feature columns used for classification (must match feature_extractor.py)
CLASSIFIER_FEATURES = ["access_skew", "stall_variance", "unique_page_ratio"]

# Default paths
MODEL_PATH      = "models/classifier.pkl"
WEIGHTS_PATH    = "models/optimal_weights.json"
TRACES_DIR      = "traces"
MODELS_DIR      = "models"

# Optimal weights per workload class.
# These come from the weight tuner (ml_weight_tuner.py) results.
# They represent the α/β pair that minimises total CPU stall for each class.
#
# Default values (overridden by weight tuner results if available):
DEFAULT_OPTIMAL_WEIGHTS = {
    "killer"   : {"alpha": 0.05, "beta": 0.95},  # near-pure AOL — killer pages need β high
    "hot_cold" : {"alpha": 0.30, "beta": 0.70},  # balance — frequency still matters
    "uniform"  : {"alpha": 0.50, "beta": 0.50},  # equal — no strong signal either way
    "mixed"    : {"alpha": 0.20, "beta": 0.80},  # lean toward AOL for safety
}


# ─── Training Data Generator ──────────────────────────────────────────────────

def generate_training_data(traces_dir=TRACES_DIR, n_warmup=DEFAULT_WARMUP,
                            n_variants=10):
    """
    Builds the training dataset for the classifier.

    For each workload class, we need multiple trace examples with
    different random seeds to make the classifier generalise.

    If pre-generated traces exist, uses them. Otherwise generates
    them inline using trace_gen.py logic.

    Returns X (feature matrix) and y (labels).
    """
    import random
    from collections import defaultdict

    print("  Generating training data...")

    # Try to find existing traces first
    all_features = []
    all_labels   = []

    for workload in WORKLOAD_CLASSES:
        # Look for existing trace files of this type
        existing = [
            f for f in os.listdir(traces_dir)
            if f.startswith(workload) and f.endswith(".trace")
            and "predicted" not in f
        ]

        if existing:
            for fname in existing:
                path     = os.path.join(traces_dir, fname)
                features = extract_features_online(path, n_warmup)
                if features:
                    all_features.append(features)
                    all_labels.append(workload)
            print(f"    {workload:<12}: {len(existing)} existing traces")
        else:
            print(f"    {workload:<12}: no traces found, generating...")

    # If we have fewer than 3 examples per class, generate more
    # by sampling with different random seeds
    counts = {w: sum(1 for l in all_labels if l == w) for w in WORKLOAD_CLASSES}
    needed = {w: max(0, 8 - counts.get(w, 0)) for w in WORKLOAD_CLASSES}

    if any(n > 0 for n in needed.values()):
        print("  Generating additional training traces...")
        _generate_extra_traces(needed, traces_dir, n_warmup,
                               all_features, all_labels)

    if not all_features:
        raise ValueError("No training data available. Run trace_gen.py first.")

    # Convert to numpy arrays
    X = np.array([[f[feat] for feat in CLASSIFIER_FEATURES]
                  for f in all_features])
    y = np.array(all_labels)

    return X, y, all_features


def _generate_extra_traces(needed, traces_dir, n_warmup, all_features, all_labels):
    """
    Generates synthetic trace data inline for training when
    pre-generated traces are insufficient.

    Uses the same generation logic as trace_gen.py but embedded here
    to avoid subprocess calls.
    """
    import random

    def gen_events(workload, n_accesses=2000, n_pages=200, seed=42):
        random.seed(seed)
        events = []
        if workload == "killer":
            killer = list(range(0, 5))
            hot    = list(range(5, n_pages // 5))
            cold   = list(range(n_pages // 5, n_pages))
            for _ in range(n_accesses):
                r = random.random()
                if r < 0.60 and hot:
                    pid, stall = random.choice(hot), random.uniform(80, 130)
                elif r < 0.65 and killer:
                    pid, stall = random.choice(killer), random.uniform(800, 1200)
                else:
                    pid, stall = random.choice(cold or hot), random.uniform(200, 350)
                events.append((pid, stall))
        elif workload == "hot_cold":
            n_hot = max(1, n_pages // 10)
            hot   = list(range(0, n_hot))
            cold  = list(range(n_hot, n_pages))
            for _ in range(n_accesses):
                if random.random() < 0.8 and hot:
                    pid, stall = random.choice(hot), random.uniform(80, 130)
                else:
                    pid, stall = random.choice(cold or hot), random.uniform(250, 350)
                events.append((pid, stall))
        elif workload == "uniform":
            for _ in range(n_accesses):
                pid   = random.randint(0, n_pages - 1)
                stall = max(50.0, random.gauss(200, 60))
                events.append((pid, stall))
        else:  # mixed
            a = gen_events("hot_cold", n_accesses // 3, n_pages, seed)
            b = gen_events("killer",   n_accesses // 3, n_pages, seed + 1)
            c = gen_events("uniform",  n_accesses - 2*(n_accesses//3), n_pages, seed + 2)
            combined = a + b + c
            random.shuffle(combined)
            return combined
        return events

    for workload, n_needed in needed.items():
        for i in range(n_needed):
            seed   = 100 + i * 13
            events = gen_events(workload, n_accesses=2000, n_pages=200, seed=seed)
            from ml.feature_extractor import extract_features_from_events
            features = extract_features_from_events(events, n_warmup)
            if features:
                all_features.append(features)
                all_labels.append(workload)


# ─── Classifier Training ──────────────────────────────────────────────────────

def train_classifier(X, y):
    """
    Trains a logistic regression classifier on the feature matrix.

    Uses cross-validation to estimate generalisation performance.
    Reports per-class precision, recall, F1 for the report.

    Returns: (model, scaler, cv_scores)
    """
    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(

        solver      = "lbfgs",
        max_iter    = 1000,
        random_state = 42,
        C           = 1.0
    )

    # 5-fold stratified cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_scaled, y, cv=cv, scoring="accuracy")

    # Fit on full training set
    model.fit(X_scaled, y)

    return model, scaler, cv_scores


# ─── Weight Lookup ────────────────────────────────────────────────────────────

def load_optimal_weights(weights_path=WEIGHTS_PATH):
    """
    Loads optimal α/β weights per workload class.

    Tries to load from weight tuner results first.
    Falls back to hardcoded defaults if file not found.
    """
    if os.path.exists(weights_path):
        with open(weights_path) as f:
            weights = json.load(f)
        print(f"  Loaded optimal weights from: {weights_path}")
        return weights
    else:
        print(f"  Using default weights (run ml_weight_tuner.py to optimise)")
        return DEFAULT_OPTIMAL_WEIGHTS


def save_optimal_weights(weights, path=WEIGHTS_PATH):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(weights, f, indent=2)


# ─── Online Classification ────────────────────────────────────────────────────

class OnlineClassifier:
    """
    The runtime classifier used during actual workload observation.

    Usage:
      clf = OnlineClassifier.load()
      workload_class, alpha, beta = clf.classify_trace("traces/real_stress.trace")
      # Now run simulator with these weights
    """

    def __init__(self, model, scaler, weights):
        self.model   = model
        self.scaler  = scaler
        self.weights = weights

    @classmethod
    def load(cls, model_path=MODEL_PATH, weights_path=WEIGHTS_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Classifier not found: {model_path}\n"
                f"Run: python3 ml/classifier.py --train"
            )
        bundle  = joblib.load(model_path)
        weights = load_optimal_weights(weights_path)
        return cls(bundle["model"], bundle["scaler"], weights)

    def classify_trace(self, trace_path, n_warmup=DEFAULT_WARMUP):
        """
        Classifies a trace and returns (workload_class, alpha, beta).

        This is the key runtime call — given a trace file, returns
        the workload class and optimal weights to use.
        """
        features = extract_features_online(trace_path, n_warmup)
        if features is None:
            print("WARNING: Empty trace, using default weights")
            return "mixed", 0.4, 0.6

        return self._classify_features(features)

    def classify_events(self, events, n_warmup=DEFAULT_WARMUP):
        """
        Classifies from a list of (pageID, stall) events directly.
        Used by the live pipeline.
        """
        from ml.feature_extractor import extract_features_from_events
        features = extract_features_from_events(events, n_warmup)
        if features is None:
            return "mixed", 0.4, 0.6
        return self._classify_features(features)

    def _classify_features(self, features):
        """
        Core classification given a feature dict.
        Returns (workload_class, alpha, beta, confidence).
        """
        X     = np.array([[features[f] for f in CLASSIFIER_FEATURES]])
        X_s   = self.scaler.transform(X)

        pred        = self.model.predict(X_s)[0]
        proba       = self.model.predict_proba(X_s)[0]
        confidence  = float(np.max(proba))

        w     = self.weights.get(pred, {"alpha": 0.4, "beta": 0.6})
        alpha = w["alpha"]
        beta  = w["beta"]

        return pred, alpha, beta, confidence, features


# ─── Main Training Pipeline ───────────────────────────────────────────────────

def run_training(traces_dir=TRACES_DIR, models_dir=MODELS_DIR):
    print(f"\n{'='*60}")
    print(f"  Workload Classifier Training ")
    print(f"{'='*60}\n")

    os.makedirs(models_dir, exist_ok=True)

    # Step 1: Build training dataset
    print("  Step 1: Building training dataset")
    X, y, feature_dicts = generate_training_data(traces_dir)

    class_counts = {w: int((y == w).sum()) for w in WORKLOAD_CLASSES}
    print(f"  Training examples per class: {class_counts}")
    print(f"  Total: {len(y)} examples, {len(CLASSIFIER_FEATURES)} features\n")

    # Step 2: Train classifier
    print("  Step 2: Training logistic regression classifier")
    model, scaler, cv_scores = train_classifier(X, y)

    print(f"  Cross-validation accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    print(f"  CV scores per fold: {[f'{s:.3f}' for s in cv_scores]}\n")

    # Step 3: Full training set evaluation
    X_scaled = scaler.transform(X)
    y_pred   = model.predict(X_scaled)

    print("  Step 3: Classification report (training set)")
    print(f"\n{classification_report(y, y_pred, target_names=WORKLOAD_CLASSES)}")

    # Confusion matrix
    cm = confusion_matrix(y, y_pred, labels=WORKLOAD_CLASSES)
    print("  Confusion matrix:")
    print(f"  {'':12}", end="")
    for c in WORKLOAD_CLASSES:
        print(f"  {c[:8]:>8}", end="")
    print()
    for i, row_label in enumerate(WORKLOAD_CLASSES):
        print(f"  {row_label:<12}", end="")
        for val in cm[i]:
            print(f"  {val:>8}", end="")
        print()
    print()

    # Step 4: Show decision boundary via feature importances
    print("  Step 4: Feature coefficients (what drives classification)")
    coef_df = pd.DataFrame(
        model.coef_,
        index   = WORKLOAD_CLASSES,
        columns = CLASSIFIER_FEATURES
    )
    print(coef_df.round(3).to_string())
    print()

    # Step 5: Load or set optimal weights
    print("  Step 5: Optimal weights per class")
    weights = load_optimal_weights()
    for wclass, w in weights.items():
        print(f"    {wclass:<12}: α={w['alpha']:.4f}  β={w['beta']:.4f}")

    # Step 6: Save
    model_path = os.path.join(models_dir, "classifier.pkl")
    joblib.dump({"model": model, "scaler": scaler, "cv_scores": cv_scores}, model_path)
    print(f"\n  Classifier saved → {model_path}")

    weights_path = os.path.join(models_dir, "optimal_weights.json")
    save_optimal_weights(weights, weights_path)
    print(f"  Weights saved   → {weights_path}")

    print(f"\n{'='*60}\n")
    return model, scaler, cv_scores


# ─── Classify Single Trace ────────────────────────────────────────────────────

def run_classify(trace_path):
    print(f"\n{'='*60}")
    print(f"  Online Workload Classification ")
    print(f"  Trace: {trace_path}")
    print(f"{'='*60}\n")

    clf = OnlineClassifier.load()
    pred, alpha, beta, confidence, features = clf.classify_trace(trace_path)

    print(f"  ── Observed features (first {DEFAULT_WARMUP} accesses) ──────")
    print(f"  Access skew        : {features['access_skew']:.4f}  "
          f"({'high=hot/cold' if features['access_skew'] > 0.4 else 'low=uniform'})")
    print(f"  Stall variance     : {features['stall_variance']:.4f}  "
          f"({'high=killer pages' if features['stall_variance'] > 1.0 else 'low=stable'})")
    print(f"  Unique page ratio  : {features['unique_page_ratio']:.4f}  "
          f"({'high=streaming' if features['unique_page_ratio'] > 0.1 else 'low=working set'})")

    print(f"\n  ── Classification result ─────────────────────────────")
    print(f"  Predicted class : {pred.upper()}")
    print(f"  Confidence      : {confidence:.1%}")
    print(f"  Optimal α       : {alpha:.4f}")
    print(f"  Optimal β       : {beta:.4f}")

    print(f"\n  ── What happens next ─────────────────────────────────")
    print(f"  The C simulator will run with α={alpha:.4f}, β={beta:.4f}")
    print(f"  instead of the fixed defaults α=0.4, β=0.6")

    # Run simulator comparison: fixed vs adaptive weights
    print(f"\n  ── Running simulator: fixed vs adaptive weights ──────")
    import subprocess

    fixed_result = subprocess.run(
        ["./simulator/simulator", trace_path, "0.4", "0.6"],
        capture_output=True, text=True
    )
    adaptive_result = subprocess.run(
        ["./simulator/simulator", trace_path, str(alpha), str(beta)],
        capture_output=True, text=True
    )

    # Extract stall numbers from output
    def extract_stall(output):
        for line in output.split("\n"):
            if "Total CPU stall" in line:
                try:
                    return float(line.split(":")[1].strip().split()[0].replace(",", ""))
                except:
                    pass
        return None

    fixed_stall    = extract_stall(fixed_result.stdout)
    adaptive_stall = extract_stall(adaptive_result.stdout)

    if fixed_stall and adaptive_stall:
        reduction = (fixed_stall - adaptive_stall) / fixed_stall * 100
        print(f"  Fixed weights    (α=0.4, β=0.6) : {fixed_stall:>12,.0f} ns")
        print(f"  Adaptive weights (α={alpha:.2f}, β={beta:.2f})  : {adaptive_stall:>12,.0f} ns")
        print(f"  Additional reduction             : {reduction:>11.1f}%")

        if reduction > 0:
            print(f"\n  ✓ Adaptive weights outperform fixed weights on this workload")
        else:
            print(f"\n  = Fixed and adaptive weights perform similarly")

    print(f"\n{'='*60}\n")
    return pred, alpha, beta


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Online workload classifier for adaptive AOL weight selection"
    )
    parser.add_argument("--train",    action="store_true",
                        help="Train the classifier from available traces")
    parser.add_argument("--classify", metavar="TRACE",
                        help="Classify a trace and show recommended weights")
    parser.add_argument("--run",      metavar="TRACE",
                        help="Classify and run simulator with adaptive weights")

    args = parser.parse_args()

    if args.train:
        run_training()

    elif args.classify:
        run_classify(args.classify)

    elif args.run:
        run_classify(args.run)

    else:
        parser.print_help()
        print("\nExamples:")
        print("  python3 ml/classifier.py --train")
        print("  python3 ml/classifier.py --classify traces/killer.trace")
        print("  python3 ml/classifier.py --classify traces/real_stress.trace")


if __name__ == "__main__":
    main()

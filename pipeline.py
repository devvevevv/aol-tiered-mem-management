#!/usr/bin/env python3
"""
Master integration pipeline for the tiered memory management system.

This script wires all components together into a single end-to-end run:

  1. OBSERVE   — attach to a real process via /proc/pagemap
                 OR use a pre-generated trace file
  2. CLASSIFY  — identify workload type from first 500 accesses
                 using the trained online classifier
  3. PREDICT   — predict stall times using ML model
  4. SIMULATE  — run C simulator with:
                   a) freq-only baseline
                   b) AOL fixed weights (α=0.4, β=0.6)
                   c) AOL adaptive weights (from classifier)
                   d) AOL adaptive + ML-predicted stall
  5. COMPARE   — head-to-head results showing improvement at each stage
  6. REPORT    — save results to CSV for graph generation

USAGE:
  # Run on a pre-generated trace
  python3 pipeline.py --trace traces/killer.trace

  # Run on a real process (launches it and observes simultaneously)
  python3 pipeline.py --cmd "./workloads/stress_workload"

  # Run on all traces and produce comparison table
  python3 pipeline.py --all

"""

import argparse
import os
import sys
import json
import subprocess
import time
import csv
from datetime import datetime

# ─── Path setup ───────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ml.feature_extractor import extract_features_online, DEFAULT_WARMUP
from ml.classifier        import OnlineClassifier, MODEL_PATH, WEIGHTS_PATH
from ml.ml_stall_predictor import (
    parse_trace, extract_features, train_model,
    predict_stalls, write_predicted_trace
)

# ─── Configuration ────────────────────────────────────────────────────────────

SIMULATOR      = "./simulator/simulator"
TRACES_DIR     = "traces"
MODELS_DIR     = "models"
RESULTS_DIR    = "results"
OBSERVER       = "observer/proc_observer.py"


# ─── Simulator Runner ─────────────────────────────────────────────────────────

def run_simulator(trace_path, alpha=None, beta=None):
    """
    Runs the C simulator on a trace file.

    If alpha/beta provided: runs AOL with custom weights.
    Otherwise: runs both AOL (fixed) and freq-only, returns comparison.

    Returns dict with stall numbers extracted from output.
    """
    if alpha is not None and beta is not None:
        cmd    = [SIMULATOR, trace_path, str(alpha), str(beta)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        stall  = _extract_stall(result.stdout)
        return {"aol_stall": stall, "output": result.stdout}
    else:
        cmd    = [SIMULATOR, trace_path]
        result = subprocess.run(cmd, capture_output=True, text=True)
        return {
            "aol_stall"  : _extract_stall_by_policy(result.stdout, "AOL"),
            "freq_stall" : _extract_stall_by_policy(result.stdout, "Freq"),
            "output"     : result.stdout
        }


def _extract_stall(output):
    """Extracts first total stall value from simulator output."""
    for line in output.split("\n"):
        if "Total CPU stall" in line:
            try:
                return float(line.split(":")[1].strip().split()[0].replace(",", ""))
            except Exception:
                pass
    return None


def _extract_stall_by_policy(output, policy_keyword):
    """
    Extracts stall for a specific policy from head-to-head comparison output.
    """
    for line in output.split("\n"):
        if policy_keyword in line and "total stall" in line:
            try:
                return float(line.split(":")[1].strip().split()[0].replace(",", ""))
            except Exception:
                pass
    return None


# ─── ML Stall Prediction ──────────────────────────────────────────────────────

def run_ml_prediction(trace_path, models_dir=MODELS_DIR):
    """
    Runs the ML stall predictor on a trace.
    Returns path to the predicted trace file.
    """
    events  = parse_trace(trace_path)
    if not events:
        return None

    df            = extract_features(events)
    model, scaler, metrics = train_model(df)

    preds     = predict_stalls(df, model, scaler)
    out_path  = trace_path.replace(".trace", "_predicted.trace")

    write_predicted_trace(df, preds, out_path, trace_path, metrics)

    return out_path, metrics


# ─── Single Trace Pipeline ────────────────────────────────────────────────────

def run_pipeline_on_trace(trace_path, label=None):
    """
    Runs the complete pipeline on a single trace file.

    Returns a results dict with all stall numbers.
    """
    trace_name = os.path.basename(trace_path).replace(".trace", "")
    label      = label or trace_name

    print(f"\n{'='*62}")
    print(f"  PIPELINE RUN: {label}")
    print(f"  Trace: {trace_path}")
    print(f"{'='*62}")

    results = {
        "trace"           : label,
        "timestamp"       : datetime.now().isoformat(),
        "freq_stall"      : None,
        "aol_fixed_stall" : None,
        "aol_adaptive_stall" : None,
        "aol_ml_stall"    : None,
        "workload_class"  : None,
        "alpha"           : None,
        "beta"            : None,
        "classifier_confidence" : None,
        "ml_r2"           : None,
        "ml_mae"          : None,
    }

    # ── Step 1: Baseline + fixed AOL ────────────────────────────────────
    print(f"\n  [1/4] Running baseline (freq-only) and fixed AOL (α=0.4, β=0.6)...")
    sim_result = run_simulator(trace_path)

    results["freq_stall"]      = sim_result.get("freq_stall")
    results["aol_fixed_stall"] = sim_result.get("aol_stall")

    if results["freq_stall"]:
        print(f"        Freq-only stall   : {results['freq_stall']:>12,.0f} ns")
    if results["aol_fixed_stall"]:
        print(f"        AOL fixed stall   : {results['aol_fixed_stall']:>12,.0f} ns")

        if results["freq_stall"] and results["freq_stall"] > 0:
            r1 = (results["freq_stall"] - results["aol_fixed_stall"]) / results["freq_stall"] * 100
            print(f"        Improvement       : {r1:>11.1f}%  (AOL vs freq-only)")

    # ── Step 2: Classify workload ────────────────────────────────────────
    print(f"\n  [2/4] Classifying workload...")
    try:
        clf  = OnlineClassifier.load(MODEL_PATH, WEIGHTS_PATH)
        classify_result = clf.classify_trace(trace_path)
        if len(classify_result) == 4:
            pred, alpha, beta, confidence = classify_result
            features = {}
        else:
            pred, alpha, beta, confidence, features = classify_result

        results["workload_class"]        = pred
        results["alpha"]                 = alpha
        results["beta"]                  = beta
        results["classifier_confidence"] = confidence

        print(f"        Workload class    : {pred.upper()}")
        print(f"        Confidence        : {confidence:.1%}")
        print(f"        Adaptive weights  : α={alpha:.4f}, β={beta:.4f}")
        print(f"        Features          : skew={features['access_skew']:.3f}  "
              f"var={features['stall_variance']:.3f}  "
              f"ratio={features['unique_page_ratio']:.3f}")

    except FileNotFoundError as e:
        print(f"        WARNING: {e}")
        print(f"        Using default weights α=0.4, β=0.6")
        alpha, beta, pred, confidence = 0.4, 0.6, "unknown", 0.0
        results.update({"workload_class": "unknown", "alpha": alpha,
                        "beta": beta, "classifier_confidence": 0.0})

    # ── Step 3: Run AOL with adaptive weights ────────────────────────────
    print(f"\n  [3/4] Running AOL with adaptive weights (α={alpha:.4f}, β={beta:.4f})...")
    adaptive_result = run_simulator(trace_path, alpha=alpha, beta=beta)
    results["aol_adaptive_stall"] = adaptive_result.get("aol_stall")

    if results["aol_adaptive_stall"]:
        print(f"        AOL adaptive stall: {results['aol_adaptive_stall']:>12,.0f} ns")

        if results["aol_fixed_stall"] and results["aol_fixed_stall"] > 0:
            r2 = (results["aol_fixed_stall"] - results["aol_adaptive_stall"]) / results["aol_fixed_stall"] * 100
            print(f"        Improvement       : {r2:>11.1f}%  (adaptive vs fixed AOL)")

    # ── Step 4: ML-predicted stall ────────────────────────────
    print(f"\n  [4/4] Running ML stall predictor...")
    try:
        predicted_trace, ml_metrics = run_ml_prediction(trace_path)
        results["ml_r2"]  = ml_metrics["r2"]
        results["ml_mae"] = ml_metrics["mae_ns"]

        print(f"        ML model R²       : {ml_metrics['r2']:.4f}")
        print(f"        ML model MAE      : {ml_metrics['mae_ns']:.2f} ns")

        # Run adaptive AOL on ML-predicted trace
        ml_adaptive_result = run_simulator(predicted_trace, alpha=alpha, beta=beta)
        results["aol_ml_stall"] = ml_adaptive_result.get("aol_stall")

        if results["aol_ml_stall"]:
            print(f"        AOL+ML stall      : {results['aol_ml_stall']:>12,.0f} ns")

            if results["freq_stall"] and results["freq_stall"] > 0:
                r3 = (results["freq_stall"] - results["aol_ml_stall"]) / results["freq_stall"] * 100
                print(f"        Improvement       : {r3:>11.1f}%  (AOL+ML vs freq-only)")

    except Exception as e:
        print(f"        WARNING: ML prediction failed: {e}")

    # ── Summary ──────────────────────────────────────────────────────────
    _print_summary(results)

    return results


def _print_summary(r):
    """Prints the final comparison table for one trace."""
    print(f"\n  {'─'*58}")
    print(f"  SUMMARY: {r['trace']}")
    print(f"  {'─'*58}")
    print(f"  {'Policy':<35} {'Stall (ns)':>12} {'vs Baseline':>12}")
    print(f"  {'─'*58}")

    baseline = r["freq_stall"] or 1

    rows = [
        ("Freq-Only Baseline",                 r["freq_stall"],         None),
        ("AOL Fixed (α=0.4, β=0.6)",           r["aol_fixed_stall"],    r["freq_stall"]),
        (f"AOL Adaptive (α={r['alpha']:.2f}, β={r['beta']:.2f})",
                                               r["aol_adaptive_stall"], r["freq_stall"]),
        ("AOL Adaptive + ML Prediction",       r["aol_ml_stall"],       r["freq_stall"]),
    ]

    for name, stall, base in rows:
        if stall is None:
            print(f"  {name:<35} {'N/A':>12} {'':>12}")
            continue
        if base and base > 0:
            pct = f"{(base - stall) / base * 100:>+.1f}%"
        else:
            pct = ""
        print(f"  {name:<35} {stall:>12,.0f} {pct:>12}")

    print(f"  {'─'*58}\n")


# ─── Batch Pipeline ───────────────────────────────────────────────────────────

def run_all_traces(traces_dir=TRACES_DIR, results_dir=RESULTS_DIR):
    """
    Runs the pipeline on all non-predicted trace files.
    Saves results to CSV for graph generation.
    """
    os.makedirs(results_dir, exist_ok=True)

    trace_files = sorted([
        f for f in os.listdir(traces_dir)
        if f.endswith(".trace") and "predicted" not in f
    ])

    if not trace_files:
        print(f"No trace files found in {traces_dir}/")
        return

    print(f"\nRunning pipeline on {len(trace_files)} traces...")

    all_results = []
    for fname in trace_files:
        path   = os.path.join(traces_dir, fname)
        result = run_pipeline_on_trace(path)
        all_results.append(result)

    # Save to CSV
    csv_path = os.path.join(results_dir, "pipeline_results.csv")
    fieldnames = list(all_results[0].keys())

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\nResults saved → {csv_path}")

    # Print master comparison table
    _print_master_table(all_results)

    return all_results


def _print_master_table(all_results):
    """Prints a combined results table across all traces."""
    print(f"\n{'='*80}")
    print(f"  MASTER RESULTS TABLE")
    print(f"{'='*80}")
    print(f"  {'Trace':<18} {'Freq(ns)':>10} {'FixedAOL':>10} "
          f"{'Adaptive':>10} {'AOL+ML':>10} {'Best%':>8}")
    print(f"  {'-'*78}")

    for r in all_results:
        freq     = r["freq_stall"]     or 0
        fixed    = r["aol_fixed_stall"] or 0
        adaptive = r["aol_adaptive_stall"] or 0
        ml       = r["aol_ml_stall"]   or 0

        best     = min(v for v in [fixed, adaptive, ml] if v and v > 0) if freq else 0
        best_pct = f"{(freq - best) / freq * 100:.1f}%" if freq > 0 else "N/A"

        print(f"  {r['trace']:<18} {freq:>10,.0f} {fixed:>10,.0f} "
              f"{adaptive:>10,.0f} {ml:>10,.0f} {best_pct:>8}")

    print(f"{'='*80}\n")


# ─── Live Process Pipeline ────────────────────────────────────────────────────

def run_pipeline_on_process(cmd, duration=20, interval=100):
    """
    Launches a process, observes it, then runs the full pipeline.

    This is the fully real-time mode:
      real process → real trace → classify → predict → simulate → compare
    """
    import tempfile

    trace_path = os.path.join(TRACES_DIR, "live_process.trace")
    os.makedirs(TRACES_DIR, exist_ok=True)

    print(f"\n{'='*62}")
    print(f"  LIVE PROCESS PIPELINE")
    print(f"  Command: {cmd}")
    print(f"{'='*62}\n")

    # Step 1: Observe the process
    print(f"  [1/5] Observing process for {duration}s...")
    observer_cmd = [
        "python3", OBSERVER,
        "--cmd", cmd,
        "--out", trace_path,
        "--duration", str(duration),
        "--interval", str(interval)
    ]

    result = subprocess.run(observer_cmd, capture_output=True, text=True)
    print(result.stdout)

    # Check trace has data
    if not os.path.exists(trace_path):
        print("ERROR: No trace file produced")
        return None

    with open(trace_path) as f:
        lines = [l for l in f if not l.startswith("#") and l.strip()]

    if len(lines) < 10:
        print(f"WARNING: Trace too small ({len(lines)} events) — "
              f"check observer permissions")
        print("Tip: sudo sysctl -w kernel.yama.ptrace_scope=0")
        return None

    print(f"  Captured {len(lines)} events")

    # Step 2-5: Run full pipeline
    return run_pipeline_on_trace(trace_path, label=f"live:{os.path.basename(cmd)}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="End-to-end tiered memory management pipeline"
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--trace",  help="Run pipeline on a trace file")
    group.add_argument("--cmd",    help="Launch a process and observe it")
    group.add_argument("--all",    action="store_true",
                       help="Run pipeline on all traces in traces/ dir")

    parser.add_argument("--duration", type=int, default=20,
                        help="Observation duration for --cmd mode (seconds)")
    parser.add_argument("--interval", type=int, default=100,
                        help="Sample interval for --cmd mode (ms)")

    args = parser.parse_args()

    print(f"\n{'='*62}")
    print(f" |  Tiered Memory Management Pipeline |")
    print(f"  AOL + ML Stall Prediction + Adaptive Classification")
    print(f"{'='*62}")

    if args.trace:
        run_pipeline_on_trace(args.trace)

    elif args.cmd:
        run_pipeline_on_process(args.cmd,
                                duration=args.duration,
                                interval=args.interval)

    elif args.all:
        run_all_traces()


if __name__ == "__main__":
    main()

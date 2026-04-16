#!/usr/bin/env python3
"""
Extracts workload characterisation features from a memory access trace.

WHY THIS EXISTS:
  The classifier (classifier.py) needs a fixed-size feature vector
  to describe "what kind of workload is this?" from just the first
  N accesses of a trace.

  This module computes three core features that together uniquely
  characterise the four workload types:

  1. ACCESS SKEW (Gini coefficient)
     How unevenly are accesses distributed across pages?
     - High (→1.0): a few pages get almost all accesses = hot/cold
     - Low  (→0.0): accesses spread evenly across pages = uniform

  2. STALL VARIANCE
     How unpredictable are stall times across pages?
     - High: some pages have very high stall, others very low = killer pages
     - Low:  all pages have similar stall times = uniform/streaming

  3. UNIQUE PAGE RATIO
     unique_pages / total_accesses
     - High: many distinct pages, each touched rarely = streaming/uniform
     - Low:  few pages touched many times = hot working set

  Together these three numbers form a fingerprint that separates:
    killer   → high stall_variance, moderate skew, low unique_ratio
    hot_cold → high skew, low stall_variance, low unique_ratio
    uniform  → low skew, low variance, HIGH unique_ratio
    mixed    → moderate values across all three

USAGE:
  from ml.feature_extractor import extract_features_online
  features = extract_features_online("traces/killer.trace", n_warmup=500)

"""

import numpy as np
from collections import defaultdict

# ─── Configuration ────────────────────────────────────────────────────────────

DEFAULT_WARMUP   = 500     # number of accesses to observe before classifying
NVM_LATENCY      = 300.0   # used for killer page threshold


# ─── Core Feature Extraction ──────────────────────────────────────────────────

def extract_features_online(trace_path, n_warmup=DEFAULT_WARMUP):
    """
    Reads the first n_warmup events from a trace and computes
    the three classification features.

    This is the ONLINE mode — in a real deployment, the classifier
    watches the first 500 accesses of a new process, then classifies
    and selects α/β weights for the rest of execution.

    Parameters:
      trace_path : path to trace file
      n_warmup   : number of initial accesses to observe

    Returns:
      dict with keys: access_skew, stall_variance, unique_page_ratio
      plus auxiliary fields for debugging
    """
    page_accesses = defaultdict(int)
    page_stalls   = defaultdict(list)
    total_events  = 0

    with open(trace_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                page_id = int(parts[0])
                stall   = float(parts[1])
            except ValueError:
                continue

            page_accesses[page_id] += 1
            page_stalls[page_id].append(stall)
            total_events += 1

            if total_events >= n_warmup:
                break

    if total_events == 0:
        return None

    return compute_features(page_accesses, page_stalls, total_events)


def extract_features_from_events(events, n_warmup=DEFAULT_WARMUP):
    """
    Same as extract_features_online but takes a list of (pageID, stall)
    tuples directly instead of reading from a file.

    Used by the live pipeline when the observer feeds events in real time.
    """
    page_accesses = defaultdict(int)
    page_stalls   = defaultdict(list)
    total_events  = 0

    for page_id, stall in events[:n_warmup]:
        page_accesses[page_id] += 1
        page_stalls[page_id].append(stall)
        total_events += 1

    if total_events == 0:
        return None

    return compute_features(page_accesses, page_stalls, total_events)


def compute_features(page_accesses, page_stalls, total_events):
    """
    Core feature computation given aggregated access and stall data.

    Returns a feature dict. All values are normalised to [0, 1] or
    comparable scales so the classifier doesn't need to scale them.
    """
    unique_pages = len(page_accesses)

    # ── Feature 1: Access Skew (Gini coefficient) ─────────────────────────
    #
    # Gini coefficient measures inequality in a distribution.
    # Used in economics to measure wealth inequality — here we apply
    # it to page access counts.
    #
    # Formula: G = (2 * Σ(i * x_i)) / (n * Σ(x_i)) - (n+1)/n
    # where x_i are sorted access counts and i is 1-indexed rank.
    #
    # G=0: all pages accessed equally (uniform workload)
    # G=1: one page gets all accesses (perfectly hot/cold)
    counts = np.array(sorted(page_accesses.values()), dtype=float)
    n      = len(counts)

    if n > 1 and counts.sum() > 0:
        index = np.arange(1, n + 1)
        gini  = (2 * np.sum(index * counts) / (n * counts.sum())) - (n + 1) / n
        gini  = float(np.clip(gini, 0.0, 1.0))
    else:
        gini = 0.0

    # ── Feature 2: Stall Variance ─────────────────────────────────────────
    #
    # For each page that has been accessed more than once, compute the
    # variance of its stall times. Then take the mean across all pages.
    #
    # High variance means some accesses to the same page are fast (good MLP)
    # and others are slow (poor MLP) — this is the killer page signature.
    # Pages with consistently high stall have high mean but low variance.
    #
    # We normalise by NVM_LATENCY² to get a scale-independent measure.
    variances = []
    for pid, stalls in page_stalls.items():
        if len(stalls) >= 2:
            variances.append(np.var(stalls))

    if variances:
        mean_variance     = float(np.mean(variances))
        # Normalise: variance of NVM_LATENCY would be ~NVM_LATENCY²
        norm_variance     = mean_variance / (NVM_LATENCY ** 2)
        norm_variance     = float(np.clip(norm_variance, 0.0, 10.0))
    else:
        mean_variance = 0.0
        norm_variance = 0.0

    # ── Feature 3: Unique Page Ratio ──────────────────────────────────────
    #
    # Fraction of accesses that go to distinct pages.
    # unique_pages / total_accesses
    #
    # Low  (0.01): 100 accesses, only 1 unique page = hot single page
    # High (1.0):  100 accesses, 100 unique pages = streaming/uniform
    #
    # This separates streaming workloads (high unique ratio) from
    # working-set workloads (low unique ratio).
    unique_page_ratio = unique_pages / total_events if total_events > 0 else 0.0

    # ── Auxiliary features (used for debugging, not classification) ───────
    all_stalls   = [s for stalls in page_stalls.values() for s in stalls]
    mean_stall   = float(np.mean(all_stalls)) if all_stalls else 0.0

    aols = [np.mean(stalls) for stalls in page_stalls.values()]
    mean_aol = float(np.mean(aols)) if aols else 0.0

    # Killer page fraction: pages with mean stall > 2x NVM latency
    killer_fraction = sum(1 for a in aols if a > 2 * NVM_LATENCY) / max(len(aols), 1)

    return {
        # ── Core classification features (3) ─────────────────────────────
        "access_skew"        : round(gini, 6),
        "stall_variance"     : round(norm_variance, 6),
        "unique_page_ratio"  : round(unique_page_ratio, 6),

        # ── Auxiliary info ────────────────────────────────────────────────
        "total_events"       : total_events,
        "unique_pages"       : unique_pages,
        "mean_stall"         : round(mean_stall, 2),
        "mean_aol"           : round(mean_aol, 2),
        "killer_fraction"    : round(killer_fraction, 6),
        "raw_stall_variance" : round(mean_variance, 2),
    }


# ─── Batch Feature Extraction ─────────────────────────────────────────────────

def extract_features_batch(trace_paths, n_warmup=DEFAULT_WARMUP, labels=None):
    """
    Extracts features from multiple traces. Returns a list of feature dicts.
    Used to build the training dataset for the classifier.

    Parameters:
      trace_paths : list of trace file paths
      n_warmup    : warmup window size
      labels      : optional list of workload labels (same length as trace_paths)
    """
    results = []
    for i, path in enumerate(trace_paths):
        features = extract_features_online(path, n_warmup)
        if features is None:
            print(f"  WARNING: Empty trace, skipping: {path}")
            continue
        features["trace_path"] = path
        if labels:
            features["label"] = labels[i]
        results.append(features)
    return results


# ─── Standalone Usage ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python3 feature_extractor.py <trace_file> [n_warmup]")
        sys.exit(1)

    trace_path = sys.argv[1]
    n_warmup   = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_WARMUP

    print(f"\nExtracting features from: {trace_path}")
    print(f"Warmup window: {n_warmup} accesses\n")

    features = extract_features_online(trace_path, n_warmup)

    if features is None:
        print("ERROR: Trace is empty or unreadable.")
        sys.exit(1)

    print(f"  {'Feature':<25} {'Value':>12}")
    print(f"  {'-'*38}")
    for k, v in features.items():
        print(f"  {k:<25} {str(v):>12}")

    print(f"\nInterpretation:")
    skew  = features["access_skew"]
    var   = features["stall_variance"]
    ratio = features["unique_page_ratio"]
    kill  = features["killer_fraction"]

    if kill > 0.01:
        print(f"  → Killer pages detected ({kill:.1%} of pages have AOL > 600ns)")
        print(f"  → Recommend: high β (AOL weight) — use β ≈ 0.9")
    elif skew > 0.4:
        print(f"  → Hot/cold workload detected (skew={skew:.3f})")
        print(f"  → Recommend: balanced weights — use α=0.4, β=0.6")
    elif ratio > 0.1:
        print(f"  → Streaming/uniform workload detected (unique_ratio={ratio:.3f})")
        print(f"  → Recommend: moderate AOL weight — use α=0.5, β=0.5")
    else:
        print(f"  → Mixed workload — use default weights α=0.4, β=0.6")

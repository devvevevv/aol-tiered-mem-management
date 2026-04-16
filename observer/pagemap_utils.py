#!/usr/bin/env python3
"""
observer/pagemap_utils.py
=========================
Utility functions for analysing pagemap data.

Provides:
  - PageStats: per-page access statistics tracker
  - analyse_trace: compute workload features from a real trace
    (used by the classifier in Phase 5)
  - print_page_summary: debug helper to inspect what was observed

These utilities are used by both the observer and the classifier.

Group 67 | Tiered Memory Management Using Performance Metrics
"""

import numpy as np
from collections import defaultdict


# ─── Per-Page Statistics Tracker ──────────────────────────────────────────────

class PageStats:
    """
    Tracks access statistics for a single memory page.

    This mirrors the C simulator's Page struct but in Python,
    used during the observation phase to accumulate stats before
    writing the trace.
    """

    def __init__(self, page_id):
        self.page_id         = page_id
        self.access_count    = 0
        self.cumulative_stall = 0.0
        self.stall_history   = []     # for computing variance
        self.first_seen      = None   # timestamp of first access
        self.last_seen       = None   # timestamp of most recent access

    def record_access(self, stall_ns, timestamp):
        self.access_count     += 1
        self.cumulative_stall += stall_ns
        self.stall_history.append(stall_ns)
        if self.first_seen is None:
            self.first_seen = timestamp
        self.last_seen = timestamp

    @property
    def aol(self):
        """Amortized Offcore Latency = average stall per access"""
        if self.access_count == 0:
            return 0.0
        return self.cumulative_stall / self.access_count

    @property
    def stall_variance(self):
        """Variance of stall times — high variance indicates irregular MLP"""
        if len(self.stall_history) < 2:
            return 0.0
        return float(np.var(self.stall_history))

    @property
    def access_interval(self):
        """Average time between accesses (seconds). Low = hot page."""
        if self.first_seen is None or self.last_seen is None:
            return float('inf')
        if self.access_count <= 1:
            return float('inf')
        total_time = self.last_seen - self.first_seen
        return total_time / (self.access_count - 1) if total_time > 0 else 0.0


# ─── Trace Analyser ───────────────────────────────────────────────────────────

def analyse_trace(trace_path, max_events=None):
    """
    Reads a trace file and computes workload characterisation features.

    These features are used by the online classifier (Phase 5) to
    determine workload type and select optimal α/β weights.

    Returns a dict of features:

    access_skew (Gini coefficient):
      Measures how unequally accesses are distributed across pages.
      0.0 = perfectly uniform (all pages accessed equally)
      1.0 = perfectly skewed (one page gets all accesses)
      High skew → hot/cold workload → freq may be sufficient
      Low skew  → uniform workload  → AOL more important

    stall_variance:
      Mean variance of stall times across all pages.
      High variance → some pages have very unpredictable stall (killer pages)
      Low variance  → stable, predictable memory behavior

    unique_page_ratio:
      unique_pages / total_accesses
      High ratio → many distinct pages, each touched rarely (streaming)
      Low ratio  → few pages touched many times (hot working set)

    mean_aol:
      Average AOL across all pages.
      High mean AOL → workload generally stall-heavy
      Low mean AOL  → workload generally cache-friendly

    killer_page_fraction:
      Fraction of pages with AOL > 2x NVM_LATENCY (600ns).
      Non-zero → killer pages present → AOL policy critical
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

            page_id = int(parts[0])
            stall   = float(parts[1])

            page_accesses[page_id] += 1
            page_stalls[page_id].append(stall)
            total_events += 1

            if max_events and total_events >= max_events:
                break

    if total_events == 0:
        return None

    unique_pages = len(page_accesses)

    # ── Gini coefficient (access skew) ────────────────────────────────────
    counts = np.array(sorted(page_accesses.values()), dtype=float)
    if len(counts) > 1 and counts.sum() > 0:
        n     = len(counts)
        index = np.arange(1, n + 1)
        gini  = (2 * np.sum(index * counts) / (n * counts.sum())) - (n + 1) / n
        gini  = max(0.0, min(1.0, gini))
    else:
        gini = 0.0

    # ── Stall variance ────────────────────────────────────────────────────
    variances = []
    for pid, stalls in page_stalls.items():
        if len(stalls) >= 2:
            variances.append(np.var(stalls))
    mean_stall_variance = float(np.mean(variances)) if variances else 0.0

    # ── AOL per page ──────────────────────────────────────────────────────
    aols = []
    for pid, stalls in page_stalls.items():
        aol = np.mean(stalls)
        aols.append(aol)

    mean_aol  = float(np.mean(aols)) if aols else 0.0

    # Killer pages: AOL > 2x NVM_LATENCY (600ns)
    NVM_LATENCY = 300.0
    killer_fraction = sum(1 for a in aols if a > 2 * NVM_LATENCY) / max(len(aols), 1)

    # ── Unique page ratio ─────────────────────────────────────────────────
    unique_page_ratio = unique_pages / total_events if total_events > 0 else 0.0

    # ── Mean stall ────────────────────────────────────────────────────────
    all_stalls = [s for stalls in page_stalls.values() for s in stalls]
    mean_stall = float(np.mean(all_stalls)) if all_stalls else 0.0

    return {
        "total_events"       : total_events,
        "unique_pages"       : unique_pages,
        "access_skew"        : round(gini, 6),
        "stall_variance"     : round(mean_stall_variance, 2),
        "unique_page_ratio"  : round(unique_page_ratio, 6),
        "mean_aol"           : round(mean_aol, 2),
        "mean_stall"         : round(mean_stall, 2),
        "killer_fraction"    : round(killer_fraction, 6),
    }


# ─── Debug Summary Printer ────────────────────────────────────────────────────

def print_page_summary(trace_path, top_n=10):
    """
    Prints the top N pages by AOL from a trace file.
    Useful for debugging — confirms killer pages have high AOL.
    """
    page_stalls = defaultdict(list)
    page_counts = defaultdict(int)

    with open(trace_path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            page_id = int(parts[0])
            stall   = float(parts[1])
            page_stalls[page_id].append(stall)
            page_counts[page_id] += 1

    # Sort pages by AOL (highest first)
    page_aols = {
        pid: np.mean(stalls)
        for pid, stalls in page_stalls.items()
    }
    sorted_pages = sorted(page_aols.items(), key=lambda x: -x[1])

    total_accesses = sum(page_counts.values())

    print(f"\n  Top {top_n} pages by AOL in: {trace_path}")
    print(f"  {'PageID':>8} {'Accesses':>10} {'Freq':>8} {'AOL(ns)':>10} {'StallVar':>12}")
    print(f"  {'-'*8:>8} {'-'*10:>10} {'-'*8:>8} {'-'*10:>10} {'-'*12:>12}")

    for pid, aol in sorted_pages[:top_n]:
        freq    = page_counts[pid] / total_accesses
        var     = np.var(page_stalls[pid]) if len(page_stalls[pid]) > 1 else 0.0
        print(f"  {pid:>8} {page_counts[pid]:>10} {freq:>8.4f} {aol:>10.1f} {var:>12.1f}")

    print()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        features = analyse_trace(sys.argv[1])
        if features is None:
            print(f"\nERROR: Trace file '{sys.argv[1]}' is empty or contains no valid events.")
            print("This usually means the observer had permission issues reading /proc/pagemap.")
            print("\nFix:")
            print("  sudo sysctl -w kernel.yama.ptrace_scope=0")
            print("  Then re-run the observer.\n")
            sys.exit(1)
        print("\nWorkload features:")
        for k, v in features.items():
            print(f"  {k:<25} : {v}")
        print()
        print_page_summary(sys.argv[1])
    else:
        print("Usage: python3 pagemap_utils.py <trace_file>")

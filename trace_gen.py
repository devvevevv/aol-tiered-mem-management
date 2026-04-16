#!/usr/bin/env python3
"""
Synthetic trace generator for the tiered memory simulator.

WHY WE NEED THIS:
  Before we have real process data, we need traces to test
  the simulator. These synthetic traces model four distinct memory
  access patterns that appear in real workloads.

  With the real process observer, it will produce traces in the SAME FORMAT as this file — so the
  simulator works identically on both synthetic and real traces.

TRACE FORMAT (one event per line):
  <pageID>  <stallTime_ns>
  Lines starting with # are comments.

WORKLOAD TYPES:
  hot_cold  : 10% of pages get 80% of accesses (Zipf-like distribution).
              Models typical applications with a working set.
              Freq-only handles this reasonably well.

  killer    : A few cold pages have enormous stall times (poor MLP).
              These pages are rarely accessed but cause CPU serialisation.
              Freq-only MISSES these. AOL CATCHES them.
              This is the workload that proves our research point.

  uniform   : All pages accessed equally, moderate stall times.
              Models streaming/sequential workloads.

  mixed     : Combination of all above.
              Most realistic — real applications have all these patterns.

Usage:
  python3 trace_gen.py --workload killer   --accesses 10000 --pages 200 --out traces/killer.trace
  python3 trace_gen.py --workload hot_cold --accesses 10000 --pages 200 --out traces/hot_cold.trace
  python3 trace_gen.py --workload uniform  --accesses 10000 --pages 200 --out traces/uniform.trace
  python3 trace_gen.py --workload mixed    --accesses 10000 --pages 200 --out traces/mixed.trace

"""

import argparse
import random
import os

# ─── Workload Generators ──────────────────────────────────────────────────────

def gen_hot_cold(n_accesses, n_pages):
    """
    Hot/Cold workload: 80% of accesses go to 10% of pages.

    This models typical application behavior — a small "working set"
    of frequently used pages (hot) and a large set of rarely touched
    pages (cold).

    Hot pages: stall ~100ns (near DRAM latency — MLP hides most latency)
    Cold pages: stall ~300ns (near NVM latency — no MLP benefit)

    Frequency-only handles this well because hot pages ARE the important
    ones here. AOL should perform similarly on this workload.
    """
    n_hot   = max(1, n_pages // 10)        # 10% of pages are hot
    hot     = list(range(0, n_hot))
    cold    = list(range(n_hot, n_pages))

    events = []
    for _ in range(n_accesses):
        if random.random() < 0.80 and hot:
            pid   = random.choice(hot)
            stall = random.uniform(80, 130)    # low stall — good MLP
        else:
            pid   = random.choice(cold) if cold else random.choice(hot)
            stall = random.uniform(250, 350)   # high stall — NVM latency
        events.append((pid, stall))

    return events


def gen_killer(n_accesses, n_pages):
    """
    Killer pages workload: a handful of cold pages cause massive CPU stalls.

    This is the CRITICAL workload for our research. It demonstrates why
    frequency alone is insufficient.

    Killer pages (5 pages):
      - Accessed rarely (~5% of all accesses)
      - Each access causes 800-1200ns stall (3-4x NVM latency)
      - This happens because these pages have NO Memory Level Parallelism:
        when accessed, the CPU must stall completely and wait

    Hot pages (~20% of total):
      - Accessed frequently (60% of accesses)
      - Low stall (~100ns) because MLP hides their latency

    Cold pages (rest):
      - Occasional accesses, moderate stall

    EXPECTED RESULT:
      Freq-only: promotes hot pages, ignores killer pages → high stall
      AOL:       promotes killer pages despite low frequency → lower stall
    """
    killer  = list(range(0, 5))                        # only 5 killer pages
    hot     = list(range(5, max(6, n_pages // 5)))     # ~20% hot pages
    cold    = list(range(max(6, n_pages // 5), n_pages))

    events = []
    for _ in range(n_accesses):
        r = random.random()

        if r < 0.60 and hot:
            # Hot pages: frequent, low stall (MLP hides latency)
            pid   = random.choice(hot)
            stall = random.uniform(80, 130)

        elif r < 0.65 and killer:
            # Killer pages: rare but DEVASTATING stall (no MLP)
            pid   = random.choice(killer)
            stall = random.uniform(800, 1200)

        else:
            # Cold pages: occasional, moderate stall
            pid   = random.choice(cold) if cold else random.choice(hot)
            stall = random.uniform(200, 350)

        events.append((pid, stall))

    return events


def gen_uniform(n_accesses, n_pages):
    """
    Uniform workload: all pages accessed with equal probability.

    Models streaming/sequential access patterns like:
      - Sequential file reads
      - Array scans
      - Video encoding

    Stall times follow a normal distribution around 200ns.
    Neither policy has a strong advantage here — all pages look similar.
    """
    events = []
    for _ in range(n_accesses):
        pid   = random.randint(0, n_pages - 1)
        stall = max(50.0, random.gauss(200, 60))   # normal dist, min 50ns
        events.append((pid, stall))

    return events


def gen_mixed(n_accesses, n_pages):
    """
    Mixed workload: combines hot/cold, killer, and uniform patterns.

    This is the most realistic workload — real applications exhibit
    all three patterns simultaneously:
      - A hot working set (hot/cold)
      - Occasional killer pages (e.g. pointer chasing off-path)
      - Background streaming (uniform)

    Generated by splitting accesses 1/3 each and shuffling.
    """
    third = n_accesses // 3
    a = gen_hot_cold(third, n_pages)
    b = gen_killer(third, n_pages)
    c = gen_uniform(n_accesses - 2 * third, n_pages)

    combined = a + b + c
    random.shuffle(combined)    # interleave all patterns realistically
    return combined


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Synthetic trace generator for tiered memory simulator"
    )
    parser.add_argument(
        "--workload",
        default="killer",
        choices=["hot_cold", "killer", "uniform", "mixed"],
        help="Type of memory access pattern to generate"
    )
    parser.add_argument(
        "--accesses",
        type=int,
        default=10000,
        help="Total number of memory access events to generate"
    )
    parser.add_argument(
        "--pages",
        type=int,
        default=200,
        help="Number of distinct pages in the address space"
    )
    parser.add_argument(
        "--out",
        default="traces/default.trace",
        help="Output trace file path"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    args = parser.parse_args()

    # Set random seed for reproducibility
    # Using the same seed always produces the same trace — important for
    # fair comparison between AOL and freq-only (same trace, different policy)
    random.seed(args.seed)

    # Select and run the appropriate generator
    generators = {
        "hot_cold" : gen_hot_cold,
        "killer"   : gen_killer,
        "uniform"  : gen_uniform,
        "mixed"    : gen_mixed,
    }
    events = generators[args.workload](args.accesses, args.pages)

    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(args.out) if os.path.dirname(args.out) else ".", exist_ok=True)

    # Write trace file
    with open(args.out, "w") as f:
        # Header comment with generation parameters
        f.write(f"# Synthetic trace generated by trace_gen.py\n")
        f.write(f"# workload={args.workload}  accesses={args.accesses}  "
                f"pages={args.pages}  seed={args.seed}\n")
        f.write(f"# Format: <pageID> <stallTime_ns>\n")
        f.write(f"#\n")
        for pid, stall in events:
            f.write(f"{pid} {stall:.2f}\n")

    print(f"[trace_gen] Workload : {args.workload}")
    print(f"[trace_gen] Events   : {len(events)}")
    print(f"[trace_gen] Pages    : {args.pages}")
    print(f"[trace_gen] Seed     : {args.seed}")
    print(f"[trace_gen] Output   : {args.out}")


if __name__ == "__main__":
    main()

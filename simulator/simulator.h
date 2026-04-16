/*
 * Central header file for the tiered memory simulator.
 * Every other .c file includes this.
 *
 * This file defines:
 *   - Constants (alpha, beta, thresholds, latencies)
 *   - Data structures (Page, System, Policy)
 *   - Function prototypes for all modules
 *
 */

#ifndef SIMULATOR_H
#define SIMULATOR_H

/* ─── Standard library includes ─────────────────────────────────────────── */
#define _POSIX_C_SOURCE 199309L   /* needed for clock_gettime */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ─────────────────────────────────────────────────────────────────────────
 * CONSTANTS
 * ───────────────────────────────────────────────────────────────────────── */

/*
 * Scoring weights.
 * alpha weights raw access frequency.
 * beta weights the Amortized Offcore Latency (AOL).
 * alpha + beta should equal 1.0.
 * These are the DEFAULT values — the ML weight tuner will find better ones.
 */
#define ALPHA              0.4
#define BETA               0.6

/*
 * Memory tier latencies in nanoseconds.
 * DRAM_LATENCY : fast tier — typical DDR4 latency ~100ns
 * NVM_LATENCY  : slow tier — typical NVM/Optane latency ~300ns
 * NVM_LATENCY is also used to normalise AOL in the scoring formula.
 */
#define DRAM_LATENCY       100.0
#define NVM_LATENCY        300.0

/*
 * Migration thresholds (hysteresis mechanism).
 * A page in NVM is promoted to DRAM  if score >= PROMOTE_THRESHOLD.
 * A page in DRAM is demoted  to NVM   if score <= DEMOTE_THRESHOLD.
 * The gap between them is the "buffer zone" that prevents thrashing
 * (pages endlessly bouncing between tiers).
 */
#define PROMOTE_THRESHOLD  0.30
#define DEMOTE_THRESHOLD   0.18

/*
 * Maximum number of unique pages the simulator can track.
 * 4096 is sufficient for all our test workloads.
 */
#define MAX_PAGES          4096

/*
 * How often (in number of accesses) to run a full sweep of all pages.
 * After every SWEEP_INTERVAL accesses, every tracked page is re-evaluated.
 * This catches pages whose scores have drifted over time.
 */
#define SWEEP_INTERVAL     100

/* ─────────────────────────────────────────────────────────────────────────
 * TYPES
 * ───────────────────────────────────────────────────────────────────────── */

/*
 * Tier — which memory tier a page currently lives in.
 * DRAM = fast tier (low latency, limited capacity)
 * NVM  = slow tier (high latency, large capacity)
 */
typedef enum {
    DRAM,
    NVM
} Tier;

/*
 * Page — represents one 4KB memory page being tracked by the simulator.
 *
 * pageID          : unique identifier for this page (e.g. virtual page number)
 * accessCount     : total number of times this page has been accessed
 * cumulativeStall : total CPU stall time caused by accesses to this page (ns)
 * currentTier     : where this page currently lives (DRAM or NVM)
 */
typedef struct {
    int    pageID;
    long   accessCount;
    double cumulativeStall;
    Tier   currentTier;
} Page;

/*
 * System — global state of the entire tiered memory system.
 *
 * pages[]       : array of all tracked pages
 * pageCount     : how many pages are currently being tracked
 * totalAccesses : total number of memory accesses seen so far
 * promotions    : number of NVM→DRAM migrations performed
 * demotions     : number of DRAM→NVM migrations performed
 * totalStall    : cumulative effective CPU stall across all accesses
 *                 (uses tier-aware latency, not raw trace stall)
 */
typedef struct {
    Page   pages[MAX_PAGES];
    int    pageCount;
    long   totalAccesses;
    long   promotions;
    long   demotions;
    double totalStall;
} System;

/*
 * Policy — which scoring policy to use.
 *
 * POLICY_AOL       : proposed policy — Score = α×freq + β×(AOL/NVM_LATENCY)
 * POLICY_FREQ_ONLY : baseline policy — Score = freq only (traditional hotness)
 *
 * Both policies use the same migrate/demote thresholds and sweep interval.
 * The only difference is the scoring formula.
 */
typedef enum {
    POLICY_AOL,
    POLICY_FREQ_ONLY
} Policy;

/* ─────────────────────────────────────────────────────────────────────────
 * FUNCTION PROTOTYPES
 * Defined in their respective .c files.
 * ───────────────────────────────────────────────────────────────────────── */

/* score.c — scoring and migration logic */
double computeFreq(Page *page, System *sys);
double computeAOL(Page *page);
double computeScore(Page *page, System *sys, Policy policy);
double computeScoreWeighted(Page *page, System *sys, double alpha, double beta);
void   evaluatePage(Page *page, System *sys, Policy policy);
void   evaluatePageWeighted(Page *page, System *sys, double alpha, double beta);
void   runSweep(System *sys, Policy policy);

/* access.c — access handler and system helpers */
void   initSystem(System *sys);
Page  *findOrCreatePage(System *sys, int pageID);
void   handleAccess(System *sys, int pageID, double stallTime, Policy policy);
void   handleAccessWeighted(System *sys, int pageID, double stallTime,
                             double alpha, double beta);

/* metrics.c — reporting */
void   reportMetrics(System *sys, Policy policy, double elapsedMs);
void   reportComparison(System *sysAOL, System *sysFreq);

#endif /* SIMULATOR_H */

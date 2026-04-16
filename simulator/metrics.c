/*
 * Prints simulation results in a readable format.
 *
 * reportMetrics()    : detailed results for one policy run
 * reportComparison() : head-to-head AOL vs Freq-Only comparison
 *
 * These numbers are what go into your report's results tables.
 *
 */

#include "simulator.h"

/* ─────────────────────────────────────────────────────────────────────────
 * reportMetrics
 * -------------
 * Prints a full summary for one policy run after the trace completes.
 *
 * Key metrics explained:
 *
 * Total CPU stall:
 *   Sum of effective stall across all accesses. Lower is better.
 *   This is the primary metric — it represents real CPU time wasted
 *   waiting for memory. AOL should produce lower stall than freq-only.
 *
 * Avg stall / access:
 *   Total stall divided by number of accesses. Useful for comparing
 *   workloads of different lengths.
 *
 * DRAM hit rate:
 *   Fraction of accesses served from fast DRAM (approximated from
 *   final tier assignments). Higher is better, but not the primary
 *   metric — a policy that puts the RIGHT pages in DRAM (killer pages)
 *   is better than one that maximises DRAM hits indiscriminately.
 *
 * Promotions / Demotions:
 *   Migration counts. Very high values suggest thrashing.
 *   The hysteresis mechanism should keep this reasonable.
 * ───────────────────────────────────────────────────────────────────────── */
void reportMetrics(System *sys, Policy policy, double elapsedMs) {
    const char *policyName = (policy == POLICY_AOL)
                             ? "AOL (Proposed)"
                             : "Freq-Only (Baseline)";

    /* Count pages in each tier at end of simulation */
    int inDRAM = 0, inNVM = 0;
    for (int i = 0; i < sys->pageCount; i++) {
        if (sys->pages[i].currentTier == DRAM) inDRAM++;
        else                                    inNVM++;
    }

    /*
     * Approximate DRAM hit rate.
     * We count total accesses to pages that ended up in DRAM.
     * This is an approximation — exact tracking would require
     * per-access tier logging which adds overhead.
     */
    long dramHits = 0;
    for (int i = 0; i < sys->pageCount; i++) {
        if (sys->pages[i].currentTier == DRAM)
            dramHits += sys->pages[i].accessCount;
    }
    double dramHitRate = (sys->totalAccesses > 0)
                         ? (100.0 * dramHits / sys->totalAccesses)
                         : 0.0;

    /* Average effective stall per memory access */
    double avgStall = (sys->totalAccesses > 0)
                      ? sys->totalStall / sys->totalAccesses
                      : 0.0;

    printf("\n");
    printf("╔══════════════════════════════════════════════════════╗\n");
    printf("║  RESULTS: %-42s                                      ║\n", policyName);
    printf("╠══════════════════════════════════════════════════════╣\n");
    printf("║  Total accesses          : %-26ld                    ║\n", sys->totalAccesses);
    printf("║  Unique pages tracked    : %-26d                     ║\n", sys->pageCount);
    printf("╠══════════════════════════════════════════════════════╣\n");
    printf("║  Pages in DRAM (final)   : %-26d                     ║\n", inDRAM);
    printf("║  Pages in NVM  (final)   : %-26d                     ║\n", inNVM);
    printf("╠══════════════════════════════════════════════════════╣\n");
    printf("║  Promotions (NVM→DRAM)   : %-26ld                    ║\n", sys->promotions);
    printf("║  Demotions  (DRAM→NVM)   : %-26ld                    ║\n", sys->demotions);
    printf("╠══════════════════════════════════════════════════════╣\n");
    printf("║  Total CPU stall (ns)    : %-26.0f                   ║\n", sys->totalStall);
    printf("║  Avg stall/access (ns)   : %-26.2f                   ║\n", avgStall);
    printf("║  DRAM hit rate           : %-25.2f%%                 ║\n", dramHitRate);
    printf("╠══════════════════════════════════════════════════════╣\n");
    printf("║  Sim wall time           : %-23.3f ms                ║\n", elapsedMs);
    printf("╚══════════════════════════════════════════════════════╝\n");
    printf("\n");
}

/* ─────────────────────────────────────────────────────────────────────────
 * reportComparison
 * ----------------
 * Prints a head-to-head comparison between AOL and Freq-Only.
 *
 * This is the most important output — it directly quantifies the
 * benefit of the AOL metric over the traditional baseline.
 *
 * Stall reduction % is the headline result for your report.
 * A positive value means AOL caused less CPU stall than freq-only.
 * ───────────────────────────────────────────────────────────────────────── */
void reportComparison(System *sysAOL, System *sysFreq) {
    double stallDiff = sysFreq->totalStall - sysAOL->totalStall;
    double stallPct  = (sysFreq->totalStall > 0)
                       ? 100.0 * stallDiff / sysFreq->totalStall
                       : 0.0;

    long migAOL  = sysAOL->promotions  + sysAOL->demotions;
    long migFreq = sysFreq->promotions + sysFreq->demotions;

    printf("╔══════════════════════════════════════════════════════╗\n");
    printf("║            HEAD-TO-HEAD COMPARISON                   ║\n");
    printf("╠══════════════════════════════════════════════════════╣\n");
    printf("║  AOL   total stall   : %-28.0f ns                    ║\n", sysAOL->totalStall);
    printf("║  Freq  total stall   : %-28.0f ns                    ║\n", sysFreq->totalStall);
    printf("║  Stall reduction     : %-24.0f ns (%.1f%%)           ║\n", stallDiff, stallPct);
    printf("╠══════════════════════════════════════════════════════╣\n");
    printf("║  AOL  migrations     : %-28ld                        ║\n", migAOL);
    printf("║  Freq migrations     : %-28ld                        ║\n", migFreq);
    printf("╠══════════════════════════════════════════════════════╣\n");

    if (stallDiff > 0) {
        printf("║  ✓ AOL reduces CPU stall vs freq-only baseline       ║\n");
    } else if (stallDiff < 0) {
        printf("║  ✗ Freq-only performs better on this workload        ║\n");
    } else {
        printf("║  = Policies perform identically on this workload     ║\n");
    }

    printf("╚══════════════════════════════════════════════════════╝\n\n");
}

/*
 * Entry point for the tiered memory simulator.
 *
 * Three modes of operation:
 *
 *   ./simulator --demo
 *     Runs the 4-access example from the design document.
 *     Use this to verify the implementation is correct.
 *     Page 5 should score 0.8900 and be promoted to DRAM.
 *
 *   ./simulator <trace_file>
 *     Reads a trace file and runs BOTH policies (AOL and Freq-Only)
 *     on it, then prints a head-to-head comparison.
 *     This is the main evaluation mode.
 *
 *   ./simulator <trace_file> <alpha> <beta>
 *     Runs AOL policy with custom weights (used by the ML pipeline
 *     after the classifier determines optimal weights for a workload).
 *
 * Trace file format (one event per line):
 *   <pageID>  <stallTime_ns>
 *   Lines starting with # are comments and are skipped.
 *
 */

#include "simulator.h"

/* ─────────────────────────────────────────────────────────────────────────
 * runTrace
 * --------
 * Reads a trace file line by line and feeds each event to handleAccess().
 * Returns 0 on success, -1 if the file cannot be opened.
 * ───────────────────────────────────────────────────────────────────────── */
static int runTrace(System *sys, const char *tracePath, Policy policy) {
    FILE *fp = fopen(tracePath, "r");
    if (!fp) {
        fprintf(stderr, "ERROR: Cannot open trace file '%s'\n", tracePath);
        return -1;
    }

    char   line[256];
    int    pageID;
    double stallTime;
    long   lineNum = 0;

    while (fgets(line, sizeof(line), fp)) {
        lineNum++;

        /* Skip comment lines and blank lines */
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r')
            continue;

        /* Parse: expect exactly "pageID stallTime" per line */
        if (sscanf(line, "%d %lf", &pageID, &stallTime) != 2) {
            fprintf(stderr, "WARNING: Malformed line %ld (skipped): %s",
                    lineNum, line);
            continue;
        }

        if (pageID < 0) {
            fprintf(stderr, "WARNING: Negative pageID on line %ld (skipped)\n",
                    lineNum);
            continue;
        }

        handleAccess(sys, pageID, stallTime, policy);
    }

    fclose(fp);
    return 0;
}

/* ─────────────────────────────────────────────────────────────────────────
 * runTraceWeighted
 * ----------------
 * Same as runTrace but uses custom alpha/beta weights.
 * Used when the classifier has selected workload-specific weights.
 * ───────────────────────────────────────────────────────────────────────── */
static int runTraceWeighted(System *sys, const char *tracePath,
                             double alpha, double beta) {
    FILE *fp = fopen(tracePath, "r");
    if (!fp) {
        fprintf(stderr, "ERROR: Cannot open trace file '%s'\n", tracePath);
        return -1;
    }

    char   line[256];
    int    pageID;
    double stallTime;
    long   lineNum = 0;

    while (fgets(line, sizeof(line), fp)) {
        lineNum++;
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        if (sscanf(line, "%d %lf", &pageID, &stallTime) != 2) continue;
        if (pageID < 0) continue;

        handleAccessWeighted(sys, pageID, stallTime, alpha, beta);
    }

    fclose(fp);
    return 0;
}

/* ─────────────────────────────────────────────────────────────────────────
 * runDemo
 * -------
 *
 * Expected output:
 *   Page 5:  accessCount=3, cumulativeStall=885, score=0.8900 → DRAM
 *   Page 12: accessCount=1, cumulativeStall=10,  score=0.1200 → NVM
 *
 * Manual calculation:
 *   freq  = 3/4 = 0.75
 *   AOL   = (280+295+310)/3 = 295ns
 *   score = (0.4 × 0.75) + (0.6 × 295/300)
 *         = 0.30 + 0.59
 *         = 0.8900    (>= PROMOTE_THRESHOLD of 0.30 → promoted)
 * ───────────────────────────────────────────────────────────────────────── */
static void runDemo(void) {
    System sys;
    initSystem(&sys);

    printf("\n[DEMO] Running design-doc example (4 hardcoded accesses)...\n");
    printf("[DEMO] Expected: page 5 → score 0.8900 → DRAM\n");
    printf("[DEMO]           page 12 → score 0.1200 → NVM\n\n");


    handleAccess(&sys, 5,  280.0, POLICY_AOL);
    handleAccess(&sys, 5,  295.0, POLICY_AOL);
    handleAccess(&sys, 12,  10.0, POLICY_AOL);
    handleAccess(&sys, 5,  310.0, POLICY_AOL);

    /* Print per-page details to verify correctness */
    printf("  %-8s %-12s %-16s %-10s %-8s\n",
           "PageID", "AccessCount", "CumStall(ns)", "Score", "Tier");
    printf("  %-8s %-12s %-16s %-10s %-8s\n",
           "------", "-----------", "------------", "-----", "----");

    for (int i = 0; i < sys.pageCount; i++) {
        Page   *p     = &sys.pages[i];
        double  score = computeScore(p, &sys, POLICY_AOL);
        printf("  %-8d %-12ld %-16.1f %-10.4f %-8s\n",
               p->pageID,
               p->accessCount,
               p->cumulativeStall,
               score,
               p->currentTier == DRAM ? "DRAM" : "NVM");
    }

    reportMetrics(&sys, POLICY_AOL, 0.0);
}

/* ─────────────────────────────────────────────────────────────────────────
 * main
 * ────────────────────────────────────────────────────────────────────────── */
int main(int argc, char *argv[]) {
    printf("╔══════════════════════════════════════════════════════╗\n");
    printf("║  Tiered Memory Simulator                             ║\n");
    printf("║  AOL-Based Page Placement vs Freq-Only Baseline      ║\n");
    printf("╚══════════════════════════════════════════════════════╝\n");

    /* ── Mode 1: no args or --demo ──────────────────────────────────────── */
    if (argc == 1) {
        printf("\nUsage:\n");
        printf("  %s --demo                     run design-doc example\n", argv[0]);
        printf("  %s <trace>                    run both policies on trace\n", argv[0]);
        printf("  %s <trace> <alpha> <beta>     run AOL with custom weights\n\n", argv[0]);
        return 0;
    }

    if (strcmp(argv[1], "--demo") == 0) {
        runDemo();
        return 0;
    }

    const char *tracePath = argv[1];
    printf("\nTrace: %s\n", tracePath);

    /* ── Mode 3: custom weights (alpha beta provided) ───────────────────── */
    if (argc == 4) {
        double alpha = atof(argv[2]);
        double beta  = atof(argv[3]);

        printf("Custom weights: α=%.4f  β=%.4f\n", alpha, beta);

        System sysW;
        initSystem(&sysW);

        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        if (runTraceWeighted(&sysW, tracePath, alpha, beta) != 0)
            return EXIT_FAILURE;
        clock_gettime(CLOCK_MONOTONIC, &t1);

        double ms = (t1.tv_sec  - t0.tv_sec)  * 1000.0
                  + (t1.tv_nsec - t0.tv_nsec) / 1e6;

        /* Print as AOL policy for display purposes */
        reportMetrics(&sysW, POLICY_AOL, ms);
        return 0;
    }

    /* ── Mode 2: standard run — both policies on same trace ─────────────── */

    /* Run AOL policy */
    System sysAOL;
    initSystem(&sysAOL);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (runTrace(&sysAOL, tracePath, POLICY_AOL) != 0)
        return EXIT_FAILURE;
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double msAOL = (t1.tv_sec  - t0.tv_sec)  * 1000.0
                 + (t1.tv_nsec - t0.tv_nsec) / 1e6;

    reportMetrics(&sysAOL, POLICY_AOL, msAOL);

    /* Run Freq-Only baseline on the same trace */
    System sysFreq;
    initSystem(&sysFreq);

    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (runTrace(&sysFreq, tracePath, POLICY_FREQ_ONLY) != 0)
        return EXIT_FAILURE;
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double msFreq = (t1.tv_sec  - t0.tv_sec)  * 1000.0
                  + (t1.tv_nsec - t0.tv_nsec) / 1e6;

    reportMetrics(&sysFreq, POLICY_FREQ_ONLY, msFreq);

    /* Print head-to-head comparison — this is the key result */
    reportComparison(&sysAOL, &sysFreq);

    return 0;
}

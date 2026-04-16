/*
 * Handles memory access events and manages the page table.
 *
 * Every time a memory access occurs (from a trace file or live observer),
 * handleAccess() is called. It updates page statistics, evaluates
 * placement, and tracks the effective CPU stall experienced.
 *
 */

#include "simulator.h"

/* ─────────────────────────────────────────────────────────────────────────
 * initSystem
 * ----------
 * Initialises a fresh System struct with zeroed state.
 *
 * All pages start in NVM (cold start assumption) — no page has been
 * accessed yet, so none deserves to be in fast DRAM initially.
 * The simulator warms up as accesses come in and pages get promoted.
 * ───────────────────────────────────────────────────────────────────────── */
void initSystem(System *sys) {
    /* Zero out the entire struct — sets all counters to 0,
       all pointers to NULL, all tiers implicitly to 0 (which is DRAM).
       We then explicitly set each page to NVM when created. */
    memset(sys, 0, sizeof(System));
}

/* ─────────────────────────────────────────────────────────────────────────
 * findOrCreatePage
 * ----------------
 * Looks up a page by ID. Creates it if it doesn't exist yet.
 *
 * New pages always start in NVM (cold start). They must earn their
 * way into DRAM by accumulating a high enough score.
 *
 * Uses linear scan — fine for simulation scale (≤4096 pages).
 * In a real OS kernel this would be a hash table or radix tree.
 * ───────────────────────────────────────────────────────────────────────── */
Page *findOrCreatePage(System *sys, int pageID) {
    /* Search for existing page with this ID */
    for (int i = 0; i < sys->pageCount; i++) {
        if (sys->pages[i].pageID == pageID) {
            return &sys->pages[i];
        }
    }

    /* Page not found — create it */
    if (sys->pageCount >= MAX_PAGES) {
        fprintf(stderr, "ERROR: MAX_PAGES (%d) exceeded. "
                        "Increase MAX_PAGES in simulator.h\n", MAX_PAGES);
        exit(EXIT_FAILURE);
    }

    /* Initialise new page — starts cold in NVM */
    Page *p          = &sys->pages[sys->pageCount++];
    p->pageID        = pageID;
    p->accessCount   = 0;
    p->cumulativeStall = 0.0;
    p->currentTier   = NVM;    /* cold start: all new pages begin in NVM */

    return p;
}

/* ─────────────────────────────────────────────────────────────────────────
 * handleAccess
 * ------------
 * Processes one memory access event.
 *
 * Called for every line in a trace file (or every event from the live
 * process observer). This is the main event loop of the simulator.
 *
 * Parameters:
 *   sys      : the system state to update
 *   pageID   : which page was accessed
 *   stallTime: the raw CPU stall time for this access (ns), from trace.
 *              Used ONLY for computing AOL score — NOT for the
 *              effective stall metric (see below).
 *   policy   : which scoring policy to apply
 *
 * How effective stall is measured:
 *   We evaluate page placement FIRST (decide which tier the page goes to),
 *   then record the latency of the tier it now lives in as the effective
 *   stall. This means if AOL correctly promotes a killer page to DRAM,
 *   subsequent accesses pay DRAM_LATENCY (100ns) instead of NVM_LATENCY
 *   (300ns). This is how we measure the real-world benefit of good
 *   placement decisions.
 * ───────────────────────────────────────────────────────────────────────── */
void handleAccess(System *sys, int pageID, double stallTime, Policy policy) {
    /* Step 1: Find or create the page being accessed */
    Page *page = findOrCreatePage(sys, pageID);

    /* Step 2: Update page statistics with this access */
    page->accessCount++;
    page->cumulativeStall += stallTime;   /* accumulate raw stall for AOL */
    sys->totalAccesses++;

    /* Step 3: Evaluate placement — should this page move tiers? */
    evaluatePage(page, sys, policy);

    /* Step 4: Record effective stall based on where page NOW lives.
     *
     * This is the key metric: if placement was correct (killer page
     * is in DRAM), the CPU pays DRAM_LATENCY. If placement was wrong
     * (killer page still in NVM), the CPU pays NVM_LATENCY.
     *
     * AOL should make better placement decisions than freq-only,
     * resulting in lower totalStall over the trace. */
    double effectiveStall = (page->currentTier == DRAM)
                            ? DRAM_LATENCY
                            : NVM_LATENCY;
    sys->totalStall += effectiveStall;

    /* Step 5: Periodic full sweep every SWEEP_INTERVAL accesses.
     * Re-evaluates all tracked pages, not just the one just accessed. */
    if (sys->totalAccesses % SWEEP_INTERVAL == 0) {
        runSweep(sys, policy);
    }
}

/* ─────────────────────────────────────────────────────────────────────────
 * handleAccessWeighted
 * --------------------
 * Same as handleAccess but uses custom alpha/beta weights.
 *
 * Called by the adaptive pipeline (pipeline.py feeds the C simulator
 * with weights determined by the online classifier at runtime).
 * ───────────────────────────────────────────────────────────────────────── */
void handleAccessWeighted(System *sys, int pageID, double stallTime,
                           double alpha, double beta) {
    Page *page = findOrCreatePage(sys, pageID);

    page->accessCount++;
    page->cumulativeStall += stallTime;
    sys->totalAccesses++;

    /* Use weighted evaluation instead of fixed-constant evaluation */
    evaluatePageWeighted(page, sys, alpha, beta);

    double effectiveStall = (page->currentTier == DRAM)
                            ? DRAM_LATENCY
                            : NVM_LATENCY;
    sys->totalStall += effectiveStall;

    if (sys->totalAccesses % SWEEP_INTERVAL == 0) {
        /* Sweep using weighted scoring */
        for (int i = 0; i < sys->pageCount; i++) {
            evaluatePageWeighted(&sys->pages[i], sys, alpha, beta);
        }
    }
}

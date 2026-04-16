/*
 * Implements the core AOL scoring formula and page migration logic.
 *
 * This is the heart of the research contribution. The scoring formula
 * determines which pages deserve to live in fast DRAM vs slow NVM.
 *
 * The key insight: traditional policies only use frequency. We add the
 * Amortized Offcore Latency (AOL) term to capture CPU stall impact.
 *
 */

#include "simulator.h"

/* ─────────────────────────────────────────────────────────────────────────
 * computeFreq
 * -----------
 * Computes the normalised access frequency of a page.
 *
 * Formula: freq = accessCount / totalAccesses
 *
 * This gives a value in [0, 1] representing the fraction of all system
 * accesses that went to this specific page.
 *
 * A page with freq=0.5 received half of all memory accesses — very hot.
 * A page with freq=0.001 received 0.1% of accesses — cold.
 *
 * This is what traditional "hotness" policies use as their ONLY signal.
 * ───────────────────────────────────────────────────────────────────────── */
double computeFreq(Page *page, System *sys) {
    /* Guard: avoid division by zero on first access */
    if (sys->totalAccesses == 0) return 0.0;

    return (double)page->accessCount / (double)sys->totalAccesses;
}

/* ─────────────────────────────────────────────────────────────────────────
 * computeAOL
 * ----------
 * Computes the Amortized Offcore Latency (AOL) for a page.
 *
 * Formula: AOL = cumulativeStall / accessCount
 *
 * This is the average CPU stall time PER ACCESS to this page.
 *
 * Why this matters: due to Memory Level Parallelism (MLP), the CPU can
 * overlap multiple memory requests. A page accessed 1000 times with good
 * MLP might have AOL=50ns (latency hidden by parallelism). A page accessed
 * only 10 times with poor MLP might have AOL=900ns (CPU completely stalled
 * waiting for this one page). Frequency alone cannot distinguish these.
 *
 * A high AOL page is a "killer page" — it serializes CPU execution.
 * ───────────────────────────────────────────────────────────────────────── */
double computeAOL(Page *page) {
    /* Guard: avoid division by zero for pages not yet accessed */
    if (page->accessCount == 0) return 0.0;

    return page->cumulativeStall / (double)page->accessCount;
}

/* ─────────────────────────────────────────────────────────────────────────
 * computeScore
 * ------------
 * Computes the unified placement score for a page under a given policy.
 *
 * AOL Policy (proposed):
 *   Score = (α × freq) + β × (AOL / NVM_LATENCY)
 *
 *   The AOL term is normalised by NVM_LATENCY (simplified min-max
 *   normalisation) so both terms are on a comparable [0,1] scale.
 *
 *   α = 0.4 : weight for frequency component
 *   β = 0.6 : weight for AOL component
 *
 *   Example — killer page:
 *     freq = 0.01  (rarely accessed)
 *     AOL  = 900ns  (massive stall per access)
 *     score = (0.4×0.01) + (0.6×900/300) = 0.004 + 1.8 = 1.804 → PROMOTE
 *     A frequency-only policy would demote this page. We protect it.
 *
 * Freq-Only Policy (baseline):
 *   Score = freq
 *   This is what existing systems do. No AOL awareness.
 * ───────────────────────────────────────────────────────────────────────── */
double computeScore(Page *page, System *sys, Policy policy) {
    double freq = computeFreq(page, sys);

    if (policy == POLICY_FREQ_ONLY) {
        /* Baseline: ignore stall time entirely */
        return freq;
    }

    /* AOL policy: combine frequency with normalised stall latency */
    double aol     = computeAOL(page);
    double aol_norm = aol / NVM_LATENCY;   /* normalise to [0, ~∞) */

    return (ALPHA * freq) + (BETA * aol_norm);
}

/* ─────────────────────────────────────────────────────────────────────────
 * computeScoreWeighted
 * --------------------
 * Same as computeScore (AOL policy) but with CUSTOM alpha/beta weights.
 *
 * Used by the ML weight tuner and the online classifier
 * to apply workload-specific optimal weights instead of
 * the fixed defaults.
 *
 * The classifier determines workload type at runtime and passes the
 * optimal (alpha, beta) pair it learned for that workload class.
 * ───────────────────────────────────────────────────────────────────────── */
double computeScoreWeighted(Page *page, System *sys, double alpha, double beta) {
    double freq    = computeFreq(page, sys);
    double aol     = computeAOL(page);
    double aol_norm = aol / NVM_LATENCY;

    return (alpha * freq) + (beta * aol_norm);
}

/* ─────────────────────────────────────────────────────────────────────────
 * evaluatePage
 * ------------
 * Decides whether to promote, demote, or leave a page based on its score.
 *
 * This implements the HYSTERESIS mechanism (dual-threshold policy):
 *
 *   score >= PROMOTE_THRESHOLD and page is in NVM → promote to DRAM
 *   score <= DEMOTE_THRESHOLD  and page is in DRAM → demote  to NVM
 *   otherwise                                      → do nothing
 *
 * The gap between PROMOTE (0.30) and DEMOTE (0.18) is the "buffer zone".
 * A page must score significantly high to get promoted, and must drop
 * significantly low to get demoted. This prevents thrashing — where pages
 * endlessly bounce between tiers and degrade overall performance.
 * ───────────────────────────────────────────────────────────────────────── */
void evaluatePage(Page *page, System *sys, Policy policy) {
    double score = computeScore(page, sys, policy);

    if (score >= PROMOTE_THRESHOLD && page->currentTier == NVM) {
        /* Page is important enough to live in fast DRAM */
        page->currentTier = DRAM;
        sys->promotions++;

    } else if (score <= DEMOTE_THRESHOLD && page->currentTier == DRAM) {
        /* Page is no longer worth keeping in expensive DRAM */
        page->currentTier = NVM;
        sys->demotions++;
    }
    /* else: score is in the buffer zone — leave page where it is */
}

/* ─────────────────────────────────────────────────────────────────────────
 * evaluatePageWeighted
 * --------------------
 * Same as evaluatePage but uses custom alpha/beta weights.
 * Called by the adaptive pipeline when the classifier has selected
 * workload-specific optimal weights.
 * ───────────────────────────────────────────────────────────────────────── */
void evaluatePageWeighted(Page *page, System *sys, double alpha, double beta) {
    double score = computeScoreWeighted(page, sys, alpha, beta);

    if (score >= PROMOTE_THRESHOLD && page->currentTier == NVM) {
        page->currentTier = DRAM;
        sys->promotions++;
    } else if (score <= DEMOTE_THRESHOLD && page->currentTier == DRAM) {
        page->currentTier = NVM;
        sys->demotions++;
    }
}

/* ─────────────────────────────────────────────────────────────────────────
 * runSweep
 * --------
 * Periodically re-evaluates EVERY tracked page in the system.
 *
 * Why needed: evaluatePage() is called on every access, but only for the
 * page being accessed. Pages that haven't been accessed recently might
 * have stale scores. runSweep() catches these — for example, a page that
 * was hot but has gone cold, or one whose AOL has changed over time.
 *
 * Called every SWEEP_INTERVAL accesses from handleAccess().
 * ───────────────────────────────────────────────────────────────────────── */
void runSweep(System *sys, Policy policy) {
    for (int i = 0; i < sys->pageCount; i++) {
        evaluatePage(&sys->pages[i], sys, policy);
    }
}

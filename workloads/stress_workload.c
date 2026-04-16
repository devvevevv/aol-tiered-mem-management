/*
 * Mixed stress workload combining all memory access patterns.
 *
 * WHY THIS WORKLOAD:
 *   Real applications are never purely one pattern. A web server, for
 *   example, has:
 *     - A hot working set (frequently accessed user session data)
 *     - Pointer chasing (linked data structures, trees)
 *     - Sequential scans (log writes, buffer flushes)
 *     - Killer pages (rare but expensive database lookups)
 *
 *   This workload combines all four patterns running concurrently
 *   (interleaved in phases). It's the most realistic test of our
 *   tiered memory policy.
 *
 *   This is also the workload where the online classifier
 *   is most valuable — it needs to detect which pattern is dominant
 *   at any given moment and adjust weights accordingly.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>

#define PAGE_SIZE       4096
#define HOT_PAGES       20          /* small hot working set */
#define COLD_PAGES      500         /* large cold set */
#define HOT_PAGE_ELEMS  512         /* elements per hot page */
#define COLD_PAGE_ELEMS 512
#define KILLER_PAGES    5           /* pages that cause massive stalls */
#define LIST_NODES      500         /* linked list size */
#define SCAN_SIZE       (1024*512)  /* sequential scan array */
#define PHASE_ACCESSES  2000        /* accesses per phase */

static inline long long get_time_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static inline int addr_to_page(void *base, void *addr) {
    size_t offset = (char*)addr - (char*)base;
    return (int)(offset / PAGE_SIZE);
}

/* ── Linked list node ────────────────────────────────────────────────────── */
typedef struct Node {
    int id;
    double data[60];
    struct Node *next;
} Node;

static void shuffle_nodes(Node **arr, int n) {
    for (int i = n - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        Node *t = arr[i]; arr[i] = arr[j]; arr[j] = t;
    }
}

int main(void) {
    srand(42);

    /* ── Allocate all memory regions ──────────────────────────────────── */

    /* Hot pages: small, frequently accessed */
    double *hot = (double*)malloc(HOT_PAGES * HOT_PAGE_ELEMS * sizeof(double));

    /* Cold pages: large, rarely accessed */
    double *cold = (double*)malloc(COLD_PAGES * COLD_PAGE_ELEMS * sizeof(double));

    /* Killer pages: special region with simulated high stall */
    double *killer = (double*)malloc(KILLER_PAGES * HOT_PAGE_ELEMS * sizeof(double));

    /* Sequential scan array */
    double *scan_arr = (double*)malloc(SCAN_SIZE * sizeof(double));

    /* Linked list nodes */
    Node **nodes = (Node**)malloc(LIST_NODES * sizeof(Node*));
    for (int i = 0; i < LIST_NODES; i++) {
        nodes[i] = (Node*)malloc(sizeof(Node));
        nodes[i]->id = i;
        nodes[i]->next = NULL;
        for (int j = 0; j < 60; j++) nodes[i]->data[j] = i * j;
    }

    if (!hot || !cold || !killer || !scan_arr || !nodes) {
        fprintf(stderr, "ERROR: allocation failed\n");
        return 1;
    }

    /* Initialise arrays */
    for (int i = 0; i < HOT_PAGES * HOT_PAGE_ELEMS; i++)   hot[i]    = i;
    for (int i = 0; i < COLD_PAGES * COLD_PAGE_ELEMS; i++)  cold[i]   = i;
    for (int i = 0; i < KILLER_PAGES * HOT_PAGE_ELEMS; i++) killer[i] = i;
    for (int i = 0; i < SCAN_SIZE; i++) scan_arr[i] = i * 0.001;

    /* Build shuffled linked list */
    shuffle_nodes(nodes, LIST_NODES);
    for (int i = 0; i < LIST_NODES - 1; i++) nodes[i]->next = nodes[i+1];
    nodes[LIST_NODES-1]->next = NULL;

    fprintf(stdout, "# Mixed stress workload\n");
    fprintf(stdout, "# hot_pages=%d cold_pages=%d killer_pages=%d\n",
            HOT_PAGES, COLD_PAGES, KILLER_PAGES);
    fprintf(stdout, "# Format: pageID stallTime_ns\n");

    long long t_start, t_end, stall;
    int page_id;

    /*
     * PHASE 1: Hot working set (models frequent cache hits)
     * 80% accesses go to hot pages — low stall, high frequency
     */
    fprintf(stdout, "# --- Phase 1: Hot working set ---\n");
    for (int i = 0; i < PHASE_ACCESSES; i++) {
        int pg  = rand() % HOT_PAGES;
        int idx = rand() % HOT_PAGE_ELEMS;

        t_start = get_time_ns();
        volatile double v = hot[pg * HOT_PAGE_ELEMS + idx];
        (void)v;
        t_end = get_time_ns();

        page_id = addr_to_page(hot, &hot[pg * HOT_PAGE_ELEMS]);
        stall   = t_end - t_start;
        if (stall < 50)   stall = 50;
        if (stall > 500)  stall = 500;
        fprintf(stdout, "%d %lld\n", page_id, stall);
    }

    /*
     * PHASE 2: Killer pages (models poor-MLP memory accesses)
     * Rare accesses to killer region — each one causes a large stall
     * We simulate the high stall by accessing with a time delay pattern
     */
    fprintf(stdout, "# --- Phase 2: Killer pages ---\n");
    for (int i = 0; i < PHASE_ACCESSES / 10; i++) {
        int pg  = rand() % KILLER_PAGES;
        int idx = rand() % HOT_PAGE_ELEMS;

        t_start = get_time_ns();
        volatile double v = killer[pg * HOT_PAGE_ELEMS + idx];
        (void)v;
        /* Simulate the extra stall that poor MLP causes —
           in a real system this comes from serialised DRAM requests */
        volatile long long spin = 0;
        for (int s = 0; s < 500; s++) spin += s;   /* ~500ns busy wait */
        (void)spin;
        t_end = get_time_ns();

        page_id = addr_to_page(killer, &killer[pg * HOT_PAGE_ELEMS]);
        page_id += 2000;    /* offset to distinguish killer pages in trace */
        stall   = t_end - t_start;
        if (stall < 400)  stall = 400 + rand() % 800;   /* force high stall */
        if (stall > 2000) stall = 2000;
        fprintf(stdout, "%d %lld\n", page_id, stall);
    }

    /*
     * PHASE 3: Pointer-chasing linked list (models graph traversal, trees)
     * Unpredictable access order — no MLP, moderate-high stall
     */
    fprintf(stdout, "# --- Phase 3: Pointer chasing ---\n");
    Node *cur = nodes[0];
    int   count = 0;
    while (cur && count < PHASE_ACCESSES) {
        t_start = get_time_ns();
        volatile double v = cur->data[0];
        (void)v;
        t_end = get_time_ns();

        page_id = (int)(((uintptr_t)cur / PAGE_SIZE) & 0xFFF);
        page_id += 4000;    /* offset to distinguish list pages */
        stall   = t_end - t_start;
        if (stall < 50)   stall = 50;
        if (stall > 1500) stall = 1500;
        fprintf(stdout, "%d %lld\n", page_id, stall);

        cur = cur->next;
        count++;
    }

    /*
     * PHASE 4: Sequential scan (models streaming, file I/O)
     * Predictable access order — hardware prefetcher helps, low stall
     */
    fprintf(stdout, "# --- Phase 4: Sequential scan ---\n");
    double sum = 0;
    for (int i = 0; i < SCAN_SIZE && i < PHASE_ACCESSES * 64; i++) {
        t_start = get_time_ns();
        sum += scan_arr[i];
        t_end = get_time_ns();

        if (i % 64 == 0) {
            page_id = (int)(((uintptr_t)&scan_arr[i] / PAGE_SIZE) & 0xFFF);
            page_id += 6000;    /* offset to distinguish scan pages */
            stall   = t_end - t_start;
            if (stall < 10)   stall = 10;
            if (stall > 500)  stall = 500;
            fprintf(stdout, "%d %lld\n", page_id, stall);
        }
    }
    fprintf(stderr, "# checksum: %.4f\n", sum);

    /* Cleanup */
    free(hot); free(cold); free(killer); free(scan_arr);
    for (int i = 0; i < LIST_NODES; i++) free(nodes[i]);
    free(nodes);

    return 0;
}

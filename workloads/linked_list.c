/*
 * Pointer-chasing linked list workload.
 *
 * WHY THIS WORKLOAD:
 *   Linked list traversal is the canonical example of POOR Memory Level
 *   Parallelism. Each node access depends on the previous node's pointer —
 *   the CPU cannot prefetch ahead because it doesn't know the next address
 *   until it reads the current one. This creates a chain of serial cache
 *   misses with NO parallelism.
 *
 *   This directly models our "killer page" scenario:
 *     - Pages accessed in unpredictable order
 *     - Each access causes a full NVM-latency stall (no MLP to hide it)
 *     - Frequency per page is LOW (each node visited once per traversal)
 *     - But stall per access is HIGH (pointer chase = serial stall)
 *
 *   A freq-only policy ignores these pages.
 *   Our AOL policy catches them because AOL = cumulativeStall / accessCount
 *   will be very high for these pointer-chasing pages.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>

/* Number of nodes in the list */
#define NUM_NODES   2000

/* Number of times to traverse the entire list */
#define TRAVERSALS  5

/* Page size: 4KB = 4096 bytes */
#define PAGE_SIZE   4096

/* Each node holds data + a pointer to next */
typedef struct Node {
    int    id;
    double data[60];      /* pad to ~512 bytes so nodes span multiple pages */
    struct Node *next;
} Node;

static inline long long get_time_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

/*
 * shuffle
 * -------
 * Fisher-Yates shuffle — randomises the link order of nodes so that
 * traversal jumps around memory unpredictably (maximising cache misses).
 * This is what makes linked list traversal a good killer-page test.
 */
static void shuffle(Node **arr, int n) {
    for (int i = n - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        Node *tmp = arr[i];
        arr[i]    = arr[j];
        arr[j]    = tmp;
    }
}

int main(void) {
    srand(42);   /* fixed seed for reproducibility */

    /* Allocate all nodes */
    Node **nodes = (Node**)malloc(NUM_NODES * sizeof(Node*));
    if (!nodes) { fprintf(stderr, "malloc failed\n"); return 1; }

    for (int i = 0; i < NUM_NODES; i++) {
        nodes[i] = (Node*)malloc(sizeof(Node));
        if (!nodes[i]) { fprintf(stderr, "malloc failed\n"); return 1; }
        nodes[i]->id   = i;
        nodes[i]->next = NULL;
        /* Fill data with something to prevent compiler optimising away */
        for (int j = 0; j < 60; j++) nodes[i]->data[j] = (double)(i * j);
    }

    /*
     * Shuffle node order and link them up.
     * After shuffling, the list traversal jumps to random memory locations
     * — this is what causes poor MLP and high stall times.
     */
    shuffle(nodes, NUM_NODES);
    for (int i = 0; i < NUM_NODES - 1; i++) {
        nodes[i]->next = nodes[i + 1];
    }
    nodes[NUM_NODES - 1]->next = NULL;

    Node *head = nodes[0];

    fprintf(stdout, "# Linked list pointer-chasing workload\n");
    fprintf(stdout, "# nodes=%d  traversals=%d\n", NUM_NODES, TRAVERSALS);
    fprintf(stdout, "# Format: pageID stallTime_ns\n");

    /*
     * Traverse the list TRAVERSALS times.
     * Each node access:
     *   1. Dereferences the pointer (potential cache miss → stall)
     *   2. Reads node data (touches its page)
     *   3. Follows next pointer (unknown address → cannot prefetch)
     */
    for (int t = 0; t < TRAVERSALS; t++) {
        Node *cur = head;
        int   idx = 0;

        while (cur != NULL) {
            long long t_start = get_time_ns();

            /* Access node data — this is the memory access we measure */
            volatile double val = cur->data[0] + cur->data[30];
            (void)val;

            long long t_end = get_time_ns();

            /* Map node address to page ID */
            uintptr_t addr    = (uintptr_t)cur;
            int       page_id = (int)(addr / PAGE_SIZE) & 0xFFF; /* 12-bit page ID */

            long long stall = t_end - t_start;
            if (stall < 50)   stall = 50;
            if (stall > 3000) stall = 3000;

            /* Log every access */
            fprintf(stdout, "%d %lld\n", page_id, stall);

            cur = cur->next;
            idx++;
        }
    }

    /* Cleanup */
    for (int i = 0; i < NUM_NODES; i++) free(nodes[i]);
    free(nodes);

    return 0;
}

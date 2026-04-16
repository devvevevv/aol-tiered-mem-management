/*
 * Sequential array scan workload — streaming memory access pattern.
 *
 * WHY THIS WORKLOAD:
 *   Sequential array scanning represents the OPPOSITE of pointer chasing.
 *   The CPU's hardware prefetcher can detect the sequential pattern and
 *   prefetch pages ahead of time, giving excellent MLP.
 *
 *   This means:
 *     - High access frequency to each page (scanned multiple times)
 *     - Low stall per access (prefetcher hides the latency)
 *     - AOL will be low → freq-only and AOL should behave similarly
 *
 *   This workload is our CONTROL CASE — it shows that AOL doesn't
 *   hurt performance on workloads where frequency is already a good
 *   signal. A good tiered memory policy should perform at least as
 *   well as freq-only on streaming workloads.
 *
 * WHAT WE'RE MODELLING:
 *   - Video encoding/decoding
 *   - File system scans
 *   - Database table scans
 *   - NumPy array operations
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>

/* Array size: 64MB worth of doubles (8MB × 8 bytes each) */
#define ARRAY_SIZE    (8 * 1024 * 1024)

/* Number of full scans over the array */
#define NUM_SCANS     3

/* Log one access event every LOG_INTERVAL elements */
#define LOG_INTERVAL  64

#define PAGE_SIZE     4096

static inline long long get_time_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

int main(void) {
    /* Allocate large array */
    double *arr = (double*)malloc(ARRAY_SIZE * sizeof(double));
    if (!arr) {
        fprintf(stderr, "ERROR: Could not allocate %zu MB\n",
                ARRAY_SIZE * sizeof(double) / (1024 * 1024));
        return 1;
    }

    /* Initialise array */
    for (size_t i = 0; i < ARRAY_SIZE; i++) {
        arr[i] = (double)i * 0.001;
    }

    fprintf(stdout, "# Sequential array scan workload\n");
    fprintf(stdout, "# array_size=%zu doubles  scans=%d\n", (size_t)ARRAY_SIZE, NUM_SCANS);
    fprintf(stdout, "# Format: pageID stallTime_ns\n");

    double sum = 0.0;   /* prevent compiler from optimising away the scan */

    for (int scan = 0; scan < NUM_SCANS; scan++) {
        for (size_t i = 0; i < ARRAY_SIZE; i++) {

            long long t_start = get_time_ns();
            sum += arr[i];    /* sequential read — prefetcher helps here */
            long long t_end   = get_time_ns();

            /* Log every LOG_INTERVAL-th access */
            if (i % LOG_INTERVAL == 0) {
                /* Page ID from address — sequential so pages increment predictably */
                uintptr_t addr    = (uintptr_t)&arr[i];
                int       page_id = (int)((addr / PAGE_SIZE) & 0xFFFF);

                long long stall = t_end - t_start;
                /*
                 * Sequential accesses should have LOW stall times because:
                 *   1. Hardware prefetcher loads pages ahead of time
                 *   2. Multiple requests overlap (good MLP)
                 * Clamp to realistic range
                 */
                if (stall < 10)   stall = 10;
                if (stall > 1000) stall = 1000;

                fprintf(stdout, "%d %lld\n", page_id, stall);
            }
        }
    }

    /* Print sum to prevent dead code elimination */
    fprintf(stderr, "# checksum: %.2f\n", sum);

    free(arr);
    return 0;
}

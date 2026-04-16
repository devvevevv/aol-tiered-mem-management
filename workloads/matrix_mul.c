/*
 * Matrix multiplication workload for testing the tiered memory simulator.
 *
 * WHY THIS WORKLOAD:
 *   Matrix multiplication is a classic memory-intensive benchmark.
 *   It has a well-understood access pattern:
 *     - Matrix A: accessed row by row (good spatial locality)
 *     - Matrix B: accessed column by column (POOR spatial locality)
 *     - Matrix C: written row by row (good spatial locality)
 *
 *   The column-wise access of matrix B causes many cache misses and
 *   high memory stall times — exactly what our AOL metric is designed
 *   to detect and respond to.
 *
 * WHAT THIS PRODUCES:
 *   This program runs the computation and prints memory access events
 *   to stdout in trace format:  <pageID> <stallTime_ns>
 *
 *   The observer (proc_observer.py) will capture real page access data
 *   from this running process. For now, this program also self-instruments
 *   using a simple access logging mechanism so we can run it standalone.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Matrix size — 256x256 uses enough memory to cause real cache pressure */
#define N 256

/* Page size in elements (4KB page / 8 bytes per double = 512 doubles) */
#define PAGE_SIZE_ELEMS 512

/*
 * get_time_ns
 * -----------
 * Returns current time in nanoseconds using the monotonic clock.
 * Used to measure actual stall time for each memory access.
 */
static inline long long get_time_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

/*
 * get_page_id
 * -----------
 * Maps a memory address to a synthetic page ID.
 * In a real OS, this would be the virtual page number (address >> 12).
 * Here we simulate it by dividing the array offset by page size.
 */
static inline int get_page_id(void *base, void *addr) {
    size_t offset = (char*)addr - (char*)base;
    return (int)(offset / (PAGE_SIZE_ELEMS * sizeof(double)));
}

int main(void) {
    /* Allocate three NxN matrices */
    double *A = (double*)malloc(N * N * sizeof(double));
    double *B = (double*)malloc(N * N * sizeof(double));
    double *C = (double*)calloc(N * N, sizeof(double));

    if (!A || !B || !C) {
        fprintf(stderr, "ERROR: Memory allocation failed\n");
        return 1;
    }

    /* Initialise A and B with simple values */
    for (int i = 0; i < N * N; i++) {
        A[i] = (double)(i % 100) / 100.0;
        B[i] = (double)((i * 7) % 100) / 100.0;
    }

    /*
     * Print trace header
     * The observer captures this stdout output as a trace file
     */
    fprintf(stdout, "# Matrix multiplication workload  N=%d\n", N);
    fprintf(stdout, "# Format: pageID stallTime_ns\n");

    long long t_start, t_end;
    int access_count = 0;

    /*
     * Matrix multiplication: C = A × B
     *
     * The inner loop accesses B[k][j] — column-wise traversal.
     * This is cache-unfriendly: each access to B[k][j] is N*sizeof(double)
     * bytes away from B[k-1][j], likely on a different cache line.
     *
     * We measure the actual time taken for the B access to approximate
     * the memory stall time caused by cache misses.
     */
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < N; k++) {

                /* Measure time around the cache-unfriendly B access */
                t_start = get_time_ns();
                double b_val = B[k * N + j];   /* column access — poor locality */
                t_end   = get_time_ns();

                C[i * N + j] += A[i * N + k] * b_val;

                /*
                 * Log this access every 16 iterations to keep trace size
                 * manageable. Real observer captures all accesses.
                 */
                if (access_count % 16 == 0) {
                    int page_id = get_page_id(B, &B[k * N + j]);
                    long long stall = t_end - t_start;

                    /* Clamp stall to realistic range [50, 2000] ns */
                    if (stall < 50)   stall = 50;
                    if (stall > 2000) stall = 2000;

                    fprintf(stdout, "%d %lld\n", page_id, stall);
                }
                access_count++;
            }
        }
    }

    /* Also log A accesses (row-wise — should have lower stall) */
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            t_start = get_time_ns();
            volatile double a_val = A[i * N + j];   /* row access — good locality */
            (void)a_val;
            t_end   = get_time_ns();

            if ((i * N + j) % 32 == 0) {
                int page_id = get_page_id(A, &A[i * N + j]);
                /* Offset A page IDs to distinguish from B pages */
                page_id += 1000;

                long long stall = t_end - t_start;
                if (stall < 50)   stall = 50;
                if (stall > 2000) stall = 2000;

                fprintf(stdout, "%d %lld\n", page_id, stall);
            }
        }
    }

    free(A);
    free(B);
    free(C);

    return 0;
}

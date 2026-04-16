# workloads/Makefile
# ==================
# Compiles all four workload programs.
#
# -O0 : IMPORTANT — disables compiler optimisation so that memory
#       accesses are not cached in registers. We need actual memory
#       traffic to measure real stall times.
#
# Usage:
#   make              build all workloads
#   make run-all      build and run all, saving traces
#   make clean        remove binaries

CC     = gcc
CFLAGS = -O0 -Wall -std=c99 -D_POSIX_C_SOURCE=199309L    # -O0 is intentional — see above

BINS   = matrix_mul linked_list array_scan stress_workload

all: $(BINS)

matrix_mul: matrix_mul.c
	$(CC) $(CFLAGS) -o $@ $< -lm

linked_list: linked_list.c
	$(CC) $(CFLAGS) -o $@ $<

array_scan: array_scan.c
	$(CC) $(CFLAGS) -o $@ $< -lm

stress_workload: stress_workload.c
	$(CC) $(CFLAGS) -o $@ $<

# Run all workloads and save traces into ../traces/
run-all: $(BINS)
	mkdir -p ../traces
	./matrix_mul      > ../traces/matrix.trace
	./linked_list     > ../traces/linked_list.trace
	./array_scan      > ../traces/array_scan.trace
	./stress_workload > ../traces/stress.trace
	@echo "All traces saved to ../traces/"

clean:
	rm -f $(BINS)

.PHONY: all run-all clean

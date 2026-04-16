# Makefile
# ========
# Compiles the tiered memory simulator.
#
# Usage:
#   make              build the simulator
#   make demo         build and run the design-doc example
#   make clean        remove compiled files
#

CC      = gcc
# -Wall -Wextra : show all warnings (good practice)
# -O2           : optimise for speed
# -std=c99      : use C99 standard
# -lm           : link math library (needed for any math.h functions)
CFLAGS  = -Wall -Wextra -O2 -std=c99
TARGET  = simulator
SRCS    = main.c score.c access.c metrics.c
OBJS    = $(SRCS:.c=.o)

# Default target: compile everything
all: $(TARGET)

# Link all object files into final binary
$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $^ -lm

# Compile each .c file into a .o file
# simulator.h is listed as dependency — any change to it recompiles all files
%.o: %.c simulator.h
	$(CC) $(CFLAGS) -c -o $@ $<

# Run the built-in demo to verify correctness
demo: $(TARGET)
	./$(TARGET) --demo

# Remove all compiled files
clean:
	rm -f $(OBJS) $(TARGET)

.PHONY: all demo clean

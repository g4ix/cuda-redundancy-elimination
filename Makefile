# Makefile for redundancy inequality checker CUDA program

# Compilers
NVCC = nvcc
CC   = gcc 

# Compiler flags
NVCC_FLAGS = -rdc=true -arch=sm_75 -Isrc
C_FLAGS  = -std=c99 -Wall -O3

# Target executable 
TARGET = redundancy_solver

# Source files
C_SRCS = src/main.c src/utils.c
CU_SRCS = src/device/cuda_solver.cu

# Object files
OBJS = $(C_SRCS:.c=.o) $(CU_SRCS:.cu=.o)

# Directories
TEST_DIR = test
OUTPUT_DIR = out
BENCHMARK_DIR = benchmark

# Test files
TEST_FILES = $(wildcard $(TEST_DIR)/*.txt)

# Benchmark files
BENCHMARK_FILES = $(wildcard $(BENCHMARK_DIR)/*.txt)

# Output files
OUTPUT_FILES = $(patsubst $(TEST_DIR)/%.txt,$(OUTPUT_DIR)/%_out.txt,$(TEST_FILES))

.PHONY: all clean demo 

# Test verbosity
TEST_VERB = 2

# Benchmark verbosity
BENCHMARK_VERB = 0

all: $(TARGET)

# Link object files to create the executable
$(TARGET): $(OBJS)
	$(NVCC) $(NVCC_FLAGS) -o $@ $^

# Compile source files to object files
src/device/%.o: src/device/%.cu
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

src/%.o: src/%.c
	$(CC) $(C_FLAGS) -c $< -o $@

# Create output directory if it doesn't exist
$(OUTPUT_DIR):
	mkdir -p $(OUTPUT_DIR)

# Create benchmark directory if it doesn't exist
$(BENCHMARK_DIR):
	mkdir -p $(BENCHMARK_DIR)

# Demo target to run the program on test cases
demo: $(OUTPUT_FILES)

# Run the executable on each input file
$(OUTPUT_DIR)/%_out.txt: $(TEST_DIR)/%.txt $(TARGET) | $(OUTPUT_DIR)
	@echo "Running test $< and saving output to $@"
	-@./$(TARGET) $< > $@

# Clean up generated files
clean:
	@echo "Cleaning up..."
	rm -f $(OBJS) $(TARGET)
	rm -rf $(OUTPUT_DIR)
	rm -f *.nsys-rep *.sqlite


# Makefile for redundancy inequality checker CUDA program

# Compilers
NVCC = nvcc
CC   = gcc 

# Compiler flags
NVCC_FLAGS = -rdc=true -arch=sm_75 -Isrc
C_FLAGS  = -std=c99 -Wall -O3 -I/usr/local/cuda/include

# Target executable 
TARGET = redundancy_checker

# Source files
C_SRCS = src/utils.c
CU_SRCS = src/cuda_solver.cu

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

.PHONY: all clean demo profile

all: $(TARGET)

# Link object files to create the executable
$(TARGET): $(OBJS)
	$(NVCC) $(NVCC_FLAGS) -o $@ $^

# Compile source files to object files
src/%.o: src/%.cu
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

src/%.o: src/%.c
	$(CC) $(C_FLAGS) -c $< -o $@

# Create output directory if it doesn't exist
$(OUTPUT_DIR):
	mkdir -p $(OUTPUT_DIR)

# Demo target to run the program on test cases
demo: $(OUTPUT_FILES)

# Run the executable on each input file
$(OUTPUT_DIR)/%_out.txt: $(TEST_DIR)/%.txt $(TARGET) | $(OUTPUT_DIR)
	@echo "Running test $< and saving output to $@"
	-@./$(TARGET) $< > $@

# Profile target using nsys
# NB: il binario accetta UN SOLO argomento (il file di input), quindi passiamo solo $$f.
profile: $(TARGET) $(BENCHMARK_FILES)
	rm -f *.nsys-rep *.sqlite
	-@for f in $(BENCHMARK_FILES); do \
		echo "Profiling $$f with nsys"; \
		nsys profile --stats=true -o "profile_$$(basename $$f .txt)" ./$(TARGET) $$f; \
	done

# Clean up generated files
clean:
	@echo "Cleaning up..."
	rm -f $(OBJS) $(TARGET)
	rm -rf $(OUTPUT_DIR)
	rm -f *.nsys-rep *.sqlite


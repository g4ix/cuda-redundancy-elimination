# Makefile for redundancy inequality checker CUDA program

# Compilers
NVCC = nvcc
CC   = gcc

# Compiler flags
NVCC_FLAGS = -rdc=true -arch=sm_75 -Isrc
C_FLAGS  = -std=c99 -Wall -O3 -I/usr/local/cuda/include

# Target executable
TARGET = redundancy_checker

# Variante con riduzione a warp shuffle (ablation study)
TARGET_SHFL = redundancy_checker_shfl

# Baseline CPU sequenziale (confronto speedup GPU vs seriale)
TARGET_CPU = redundancy_checker_cpu

# Variante multithread OpenMP dello stesso baseline (strong scaling su CPU)
TARGET_OMP = redundancy_checker_omp

# Source files
C_SRCS = src/utils.c
CU_SRCS = src/cuda_solver.cu

# Object files
OBJS = $(C_SRCS:.c=.o) $(CU_SRCS:.cu=.o)

# Directories
TEST_DIR = test
OUTPUT_DIR = out

# Test files
TEST_FILES = $(wildcard $(TEST_DIR)/*.txt)

# Output files
OUTPUT_FILES = $(patsubst $(TEST_DIR)/%.txt,$(OUTPUT_DIR)/%_out.txt,$(TEST_FILES))

.PHONY: all clean demo shfl both cpu omp

all: $(TARGET)

# Costruisce entrambe le versioni (shared memory + warp shuffle)
both: $(TARGET) $(TARGET_SHFL)

# Link object files to create the executable
$(TARGET): $(OBJS)
	$(NVCC) $(NVCC_FLAGS) -o $@ $^

# --- Variante warp shuffle ---
# Stessa utils.o, ma cuda_solver ricompilato con -DUSE_SHFL_REDUCTION in un
# oggetto separato per non entrare in conflitto con il build di default.
shfl: $(TARGET_SHFL)

$(TARGET_SHFL): src/utils.o src/cuda_solver_shfl.o
	$(NVCC) $(NVCC_FLAGS) -o $@ $^

src/cuda_solver_shfl.o: src/cuda_solver.cu
	$(NVCC) $(NVCC_FLAGS) -DUSE_SHFL_REDUCTION -c $< -o $@

# --- Baseline CPU (C puro, nessuna dipendenza da CUDA) ---
cpu: $(TARGET_CPU)

$(TARGET_CPU): src/cpu_solver.c
	$(CC) -std=c99 -Wall -O3 -o $@ $<

# --- Variante OpenMP dello stesso sorgente (-fopenmp attiva le direttive) ---
omp: $(TARGET_OMP)

$(TARGET_OMP): src/cpu_solver.c
	$(CC) -std=c99 -Wall -O3 -fopenmp -o $@ $<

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

# Clean up generated files
clean:
	@echo "Cleaning up..."
	rm -f $(OBJS) $(TARGET) $(TARGET_SHFL) $(TARGET_CPU) $(TARGET_OMP) src/cuda_solver_shfl.o redundancy_checker_omp.exe
	rm -rf $(OUTPUT_DIR)

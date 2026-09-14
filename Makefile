# Makefile del programma CUDA per l'eliminazione di disequazioni ridondanti

# Compilatori
NVCC = nvcc
CC   = gcc

# Flag di compilazione
NVCC_FLAGS = -rdc=true -arch=sm_75 -Isrc
C_FLAGS  = -std=c99 -Wall -O3 -I/usr/local/cuda/include

# Eseguibile principale
TARGET = redundancy_checker

# Variante con riduzione a warp shuffle (ablation study)
TARGET_SHFL = redundancy_checker_shfl

# Baseline CPU sequenziale (confronto speedup GPU vs seriale)
TARGET_CPU = redundancy_checker_cpu

# Variante multithread OpenMP dello stesso baseline (strong scaling su CPU)
TARGET_OMP = redundancy_checker_omp

# Sorgenti
C_SRCS = src/utils.c
CU_SRCS = src/cuda_solver.cu

# File oggetto
OBJS = $(C_SRCS:.c=.o) $(CU_SRCS:.cu=.o)

# Cartelle
TEST_DIR = test
OUTPUT_DIR = out

# Casi di test
TEST_FILES = $(wildcard $(TEST_DIR)/*.txt)

# Output dei test
OUTPUT_FILES = $(patsubst $(TEST_DIR)/%.txt,$(OUTPUT_DIR)/%_out.txt,$(TEST_FILES))

.PHONY: all clean demo shfl both cpu omp

all: $(TARGET)

# Costruisce entrambe le versioni (shared memory + warp shuffle)
both: $(TARGET) $(TARGET_SHFL)

# Collega i file oggetto per produrre l'eseguibile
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

# Compila i sorgenti nei rispettivi file oggetto
src/%.o: src/%.cu
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

src/%.o: src/%.c
	$(CC) $(C_FLAGS) -c $< -o $@

# Crea la cartella di output se non esiste
$(OUTPUT_DIR):
	mkdir -p $(OUTPUT_DIR)

# Target dimostrativo: esegue il programma sui casi di test
demo: $(OUTPUT_FILES)

# Esegue l'eseguibile su ciascun file di input
$(OUTPUT_DIR)/%_out.txt: $(TEST_DIR)/%.txt $(TARGET) | $(OUTPUT_DIR)
	@echo "Running test $< and saving output to $@"
	-@./$(TARGET) $< > $@

# Rimuove i file generati dalla compilazione
clean:
	@echo "Cleaning up..."
	rm -f $(OBJS) $(TARGET) $(TARGET_SHFL) $(TARGET_CPU) $(TARGET_OMP) src/cuda_solver_shfl.o redundancy_checker_omp.exe
	rm -rf $(OUTPUT_DIR)

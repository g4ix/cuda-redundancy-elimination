# =============================
# Makefile per Progetto PsAP 
# =============================

NVCC = nvcc
CC   = gcc 
# Sostituire sm_50 con la compute capability della vostra GPU
NVCC_FLAGS = -rdc=true -arch=sm_75
C_FLAGS  = -std=c99 -Wall -O3

TARGET = redundancy_solver

# File sorgenti
CUDA_SRCS = src/device/cuda_solver.cu
HOST_C_SRCS = src/main.c src/host_memory_manager.c

# File oggetto
CUDA_OBJS = $(CUDA_SRCS:.cu=.o)
HOST_C_OBJS = $(HOST_C_SRCS:.c=.o)

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(CUDA_OBJS) $(HOST_C_OBJS)
	@echo "Linking objects into executable with NVCC..."
	$(NVCC) $(CUDA_OBJS) $(HOST_C_OBJS) -o $(TARGET) 

%.o: %.cu
	@echo "Compiling CUDA: $<"
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -c $< -o $@

%.o: %.c
	@echo "Compiling Host C: $<"
	$(CC) $(C_FLAGS) -c $< -o $@

clean:
	@echo "Cleaning up..."
	rm -f $(TARGET) $(CUDA_OBJS) $(HOST_C_OBJS)
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "utils.h"

// --- Configurazione e Utility ---
#define BLOCK_DIM 16
#define CUDA_CHECK(call) { \
    cudaError err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA Error: %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
}

// -----------------------------------------------------
// KERNEL LOGIC (DEVICE CODE) - Responsabilità: Calcolo M e Delta
// -----------------------------------------------------

__global__ void InequalityKernel(float* A_dev, float* C_dev, float* L_dev, float* U_dev,
                                 bool* ComparisonResults_dev, int N, int R) {

    int i = blockIdx.x * blockDim.x + threadIdx.x; 
    int j = blockIdx.y * blockDim.y + threadIdx.y; 

    if (i < N && j < N && i != j) {
        long long Delta = (long long)C_dev[j] - (long long)C_dev[i];
        long long M = 0;

        for (int k = 0; k < R; k++) {
            float a_ik = A_dev[i * R + k];
            float a_jk = A_dev[j * R + k];
            float d_k = a_jk - a_ik; 

            if (d_k > 0) {
                M += (long long)d_k * U_dev[k]; 
            } else if (d_k < 0) {
                M += (long long)d_k * L_dev[k]; 
            }
        }

        bool is_implied = (M < Delta);
        ComparisonResults_dev[j * N + i] = is_implied;
    }
}

// -----------------------------------------------------
// KERNEL LOGIC (DEVICE CODE) - Responsabilità: Riduzione/Aggregazione
// -----------------------------------------------------

__global__ void AggregationKernel(bool* ComparisonResults_dev, bool* IsRedundant_dev, int N) {

    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (j < N) {
        bool is_redundant = false;
        for (int i = 0; i < N; i++) {
            if (ComparisonResults_dev[j * N + i]) {
                is_redundant = true; 
                break;
            }
        }
        IsRedundant_dev[j] = is_redundant;
    }
}

// -----------------------------------------------------
// HOST DRIVER LOGIC (CUDA MANAGEMENT)
// -----------------------------------------------------

// Metodo Helper per Allocazione Device
void allocateDeviceMemory(int N, int R, float* &A_dev, float* &C_dev, float* &L_dev, float* &U_dev, 
                          bool* &ComparisonResults_dev, bool* &IsRedundant_dev) {
    CUDA_CHECK(cudaMalloc((void**)&A_dev, N * R * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&C_dev, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&L_dev, R * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&U_dev, R * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&ComparisonResults_dev, N * N * sizeof(bool)));
    CUDA_CHECK(cudaMalloc((void**)&IsRedundant_dev, N * sizeof(bool)));
}

// Metodo Helper per Pulizia Device
void freeDeviceMemory(float* A_dev, float* C_dev, float* L_dev, float* U_dev, 
                      bool* ComparisonResults_dev, bool* IsRedundant_dev) {
    cudaFree(A_dev);
    cudaFree(C_dev);
    cudaFree(L_dev);
    cudaFree(U_dev);
    cudaFree(ComparisonResults_dev);
    cudaFree(IsRedundant_dev);
}

/*
 * FUNZIONE WRAPPER HOST: launchCudaRedundancyCheck
 * Questa funzione è 'extern "C"' per essere chiamata dal main.c
 */
extern "C" void launchCudaRedundancyCheck(const DataContainer* data) {
    int N = data->N;
    int R = data->R;

    float *A_dev, *C_dev, *L_dev, *U_dev;
    bool *ComparisonResults_dev, *IsRedundant_dev;

    // Calcola la memoria GPU utilizzata
    size_t gpu_memory = 0;
    gpu_memory += N * R * sizeof(float);      // A_dev
    gpu_memory += N * sizeof(float);          // C_dev
    gpu_memory += R * sizeof(float);          // L_dev
    gpu_memory += R * sizeof(float);          // U_dev
    gpu_memory += N * N * sizeof(bool);       // ComparisonResults_dev
    gpu_memory += N * sizeof(bool);           // IsRedundant_dev
    
    // Memorizza il valore nella struttura (cast per rimuovere const)
    ((DataContainer*)data)->gpu_memory_used = gpu_memory;

    // 1. Allocazione Memoria Device
    allocateDeviceMemory(N, R, A_dev, C_dev, L_dev, U_dev, ComparisonResults_dev, IsRedundant_dev);

    // 2. Trasferimento Host -> Device
    CUDA_CHECK(cudaMemcpy(A_dev, data->A_host, N * R * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(C_dev, data->C_host, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(L_dev, data->L_host, R * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(U_dev, data->U_host, R * sizeof(float), cudaMemcpyHostToDevice));
    
    // 3. Configurazione e Lancio Kernel
    dim3 block1(BLOCK_DIM, BLOCK_DIM); 
    dim3 grid1((N + BLOCK_DIM - 1) / BLOCK_DIM, (N + BLOCK_DIM - 1) / BLOCK_DIM);
    InequalityKernel<<<grid1, block1>>>(A_dev, C_dev, L_dev, U_dev, ComparisonResults_dev, N, R);
    CUDA_CHECK(cudaGetLastError());
    
    dim3 block2(BLOCK_DIM);
    dim3 grid2((N + BLOCK_DIM - 1) / BLOCK_DIM);
    AggregationKernel<<<grid2, block2>>>(ComparisonResults_dev, IsRedundant_dev, N);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaDeviceSynchronize());

    // 4. Trasferimento Device -> Host (Risultato Finale)
    CUDA_CHECK(cudaMemcpy(data->IsRedundant_host, IsRedundant_dev, N * sizeof(bool), cudaMemcpyDeviceToHost));

    // 5. Pulizia Memoria Device
    freeDeviceMemory(A_dev, C_dev, L_dev, U_dev, ComparisonResults_dev, IsRedundant_dev);
}
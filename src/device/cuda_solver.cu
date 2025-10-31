#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "utils.h"

#define BLOCK_DIM 16

// Function to check for CUDA errors
#define CUDA_CHECK(call) { \
    cudaError err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA Error: %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
}

// Kernel who is responsible for calculating M and Delta, and determining implication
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

// Kernel who is responsible for aggregating the results and determining redundancy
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


// Function for allocating device memory
void allocateDeviceMemory(int N, int R, float* &A_dev, float* &C_dev, float* &L_dev, float* &U_dev, 
                          bool* &ComparisonResults_dev, bool* &IsRedundant_dev) {
    CUDA_CHECK(cudaMalloc((void**)&A_dev, N * R * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&C_dev, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&L_dev, R * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&U_dev, R * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&ComparisonResults_dev, N * N * sizeof(bool)));
    CUDA_CHECK(cudaMalloc((void**)&IsRedundant_dev, N * sizeof(bool)));
}

// Function for freeing device memory
void freeDeviceMemory(float* A_dev, float* C_dev, float* L_dev, float* U_dev, 
                      bool* ComparisonResults_dev, bool* IsRedundant_dev) {
    cudaFree(A_dev);
    cudaFree(C_dev);
    cudaFree(L_dev);
    cudaFree(U_dev);
    cudaFree(ComparisonResults_dev);
    cudaFree(IsRedundant_dev);
}

int main(int argc, char *argv[]) {
    float total_runtime =0.0f;
    size_t memory_usage = 0;

    if (argc != 2) {
        fprintf(stderr, "USAGE: %s <input_file>\n", argv[0]);
        return 1;
    }

    const char* current_filename = argv[1];
    DataContainer data = {0};

    if (!readInputFromFile(current_filename, &data)) {
        fprintf(stderr, "Failed to read input from %s\n", current_filename);
        return 1;
    }

    printSystem(&data, "INPUT DATA");
    printDomain(&data);

    int N = data->N;
    int R = data->R;
    float *A_dev, *C_dev, *L_dev, *U_dev;
    bool *ComparisonResults_dev, *IsRedundant_dev;
    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(&start));

    CUDA_CHECK(cudaMalloc((void**)&A_dev, N * R * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&C_dev, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&L_dev, R * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&U_dev, R * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&ComparisonResults_dev, N * N * sizeof(bool)));
    CUDA_CHECK(cudaMalloc((void**)&IsRedundant_dev, N * sizeof(bool)));

    max_memory_usage = max(max_memory_usage, 
        N * R * sizeof(float) +      // A_dev
          N * sizeof(float) +        // C_dev
          R * sizeof(float) +        // L_dev
          R * sizeof(float) +        // U_dev
          N * N * sizeof(bool) +     // ComparisonResults_dev
          N * sizeof(bool)           // IsRedundant_dev
        );      
    
    ((DataContainer*)data)->memory_usage = max_memory_usage;

    // Transfer data from Host to Device
    CUDA_CHECK(cudaMemcpy(A_dev, data->A_host, N * R * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(C_dev, data->C_host, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(L_dev, data->L_host, R * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(U_dev, data->U_host, R * sizeof(float), cudaMemcpyHostToDevice));

    // Configure and launch kernels
    dim3 block1(BLOCK_DIM, BLOCK_DIM);
    dim3 grid1((N + BLOCK_DIM - 1) / BLOCK_DIM, (N + BLOCK_DIM - 1) / BLOCK_DIM);
    InequalityKernel<<<grid1, block1>>>(A_dev, C_dev, L_dev, U_dev, ComparisonResults_dev, N, R);
    CUDA_CHECK(cudaGetLastError());
    
    dim3 block2(BLOCK_DIM);
    dim3 grid2((N + BLOCK_DIM - 1) / BLOCK_DIM);
    AggregationKernel<<<grid2, block2>>>(ComparisonResults_dev, IsRedundant_dev, N);
    CUDA_CHECK(cudaGetLastError());

    // Transfer results from Device to Host
    CUDA_CHECK(cudaMemcpy(data->IsRedundant_host, IsRedundant_dev, N * sizeof(bool), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(A_dev));
    CUDA_CHECK(cudaFree(C_dev));
    CUDA_CHECK(cudaFree(L_dev));
    CUDA_CHECK(cudaFree(U_dev));
    CUDA_CHECK(cudaFree(ComparisonResults_dev));
    CUDA_CHECK(cudaFree(IsRedundant_dev));

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaDeviceSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&total_runtime, start, stop));
    ((DataContainer*)data)->elapsed_time = total_runtime;

    printSummary(&data);
    freeHostMemory(&data);

    return 0;
}

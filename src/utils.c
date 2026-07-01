#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>      
#include <cuda_runtime.h>
#include "utils.h" 

// Funzione per l'allocazione della memoria Pinned sull'host
bool allocateHostMemory(DataContainer* data) {
    if (data->N <= 0 || data->R <= 0) return false;
    
    // Usiamo cudaMallocHost al posto di malloc per memoria Page-Locked (Pinned)
    cudaError_t err1 = cudaMallocHost((void**)&data->A_host, data->N * data->R * sizeof(float));
    cudaError_t err2 = cudaMallocHost((void**)&data->C_host, data->N * sizeof(float));
    cudaError_t err3 = cudaMallocHost((void**)&data->L_host, data->R * sizeof(float));
    cudaError_t err4 = cudaMallocHost((void**)&data->U_host, data->R * sizeof(float));
    cudaError_t err5 = cudaMallocHost((void**)&data->IsRedundant_host, data->N * sizeof(bool));

    // Controllo per il successo dell'allocazione
    if (err1 != cudaSuccess || err2 != cudaSuccess || err3 != cudaSuccess || 
        err4 != cudaSuccess || err5 != cudaSuccess) {
        fprintf(stderr, "Error: Pinned Memory allocation failed.\n");
        freeHostMemory(data); 
        return false;
    }

    // Azzeriamo l'array dei booleani per evitare falsi positivi
    memset(data->IsRedundant_host, 0, data->N * sizeof(bool));

    return true;
}

// Funzione per liberare la memoria Pinned sull'host
void freeHostMemory(DataContainer* data) {
    if (data->A_host) cudaFreeHost(data->A_host);
    if (data->C_host) cudaFreeHost(data->C_host);
    if (data->L_host) cudaFreeHost(data->L_host);
    if (data->U_host) cudaFreeHost(data->U_host);
    if (data->IsRedundant_host) cudaFreeHost(data->IsRedundant_host);
    
    data->A_host = NULL;
    data->C_host = NULL;
    data->L_host = NULL;
    data->U_host = NULL;
    data->IsRedundant_host = NULL;
}

// Funzione per leggere i dati di input da file
bool readInputFromFile(const char* filename, DataContainer* data) {
    FILE* inputFile = fopen(filename, "r");

    if (!inputFile) {
        fprintf(stderr, "Error: Unable to open input file: %s\n", filename);
        return false;
    }

    // 1. Legge N e R
    if (fscanf(inputFile, "%d %d", &data->N, &data->R) != 2) {
        fprintf(stderr, "Error: Unable to read N and R from file %s.\n", filename);
        fclose(inputFile);
        return false;
    }

    // 2. Alloca la memoria host (pinned memory)
    if (!allocateHostMemory(data)) {
        fclose(inputFile);
        return false;
    }

    // 3. Legge matrice A e vettore C
    for (int i = 0; i < data->N; ++i) {
        for (int j = 0; j < data->R; ++j) {
            if (fscanf(inputFile, "%f", &data->A_host[i * data->R + j]) != 1) {
                fprintf(stderr, "Error: Insufficient data for A in file %s.\n", filename);
                fclose(inputFile); freeHostMemory(data); return false;
            }
        }
        if (fscanf(inputFile, "%f", &data->C_host[i]) != 1) {
            fprintf(stderr, "Error: Missing known term for inequality %d in file %s.\n", i, filename);
            fclose(inputFile); freeHostMemory(data); return false;
        }
    }

    // 4. Legge L e U
    for (int j = 0; j < data->R; ++j) {
        if (fscanf(inputFile, "%f %f", &data->L_host[j], &data->U_host[j]) != 2) {
            fprintf(stderr, "Error: Insufficient data for domain constraints for variable x%d in file %s.\n", j, filename);
            fclose(inputFile); freeHostMemory(data); return false;
        }
    }

    fclose(inputFile);
    return true;
}

// Funzione per stampare il sistema di disequazioni
void printSystem(const DataContainer* data, const char* title) {
    printf("=== %s ===\n", title);
    printf("Number of inequalities: %d\n", data->N);
    printf("Number of variables: %d\n\n", data->R);

    for (int i = 0; i < data->N; ++i) {
        if (data->IsRedundant_host[i]) continue;

        printf("[%d] ", i);
        for (int j = 0; j < data->R; ++j) {
            printf("%+10.2f*x_%-2d ", data->A_host[i * data->R + j], j);
        }
        printf(" >= %+10.2f\n", data->C_host[i]);
    }
    printf("\n");
}

// Funzione per stampare i domini
void printDomain(const DataContainer* data) {
    printf("Domain constraints:\n");
    for (int j = 0; j < data->R; ++j) {
        printf("        L[%d] = %-10.2f <= x_%-2d <= %-10.2f = U[%d]\n", j, data->L_host[j], j, data->U_host[j], j);
    }
    printf("\n");
}

// Funzione per il sommario finale
void printSummary(const DataContainer* data) {
    printf("=== FINAL NON-REDUNDANT SYSTEM ===\n\n");
    for (int i = 0; i < data->N; ++i) {
        if (!data->IsRedundant_host[i]) {
            printf("[%d] ", i);
            for (int j = 0; j < data->R; ++j) {
                printf("%+10.2f*x_%-2d ", data->A_host[i * data->R + j], j);
            }
            printf(" >= %+10.2f\n", data->C_host[i]);
        }
    }
    printf("\n=== SUMMARY ===\n\n");

    int redundant_count = 0;
    printf("Redundant inequalities indices: ");
    bool first = true;
    for (int i = 0; i < data->N; ++i) {
        if (data->IsRedundant_host[i]) {
            if (!first) printf(", ");
            printf("%d", i);
            first = false;
            redundant_count++;
        }
    }
    if (redundant_count == 0) printf("None");
    printf("\n\n");

    printf("Total redundant inequalities: %d / %d\n", redundant_count, data->N);
    printf("Domain kernel time (ms): %.3f\n", data->domain_time);
    printf("Kernel time (ms): %.3f\n", data->kernel_time);
    printf("Total elapsed time (GPU computation): %.3f ms\n", data->elapsed_time);
    printf("GPU memory usage: %zu B (%d MB)\n", data->memory_usage, (int)(data->memory_usage / (1024 * 1024)));
}
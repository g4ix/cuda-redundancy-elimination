#pragma once
#include <stdbool.h>
#include <stddef.h>

// Data structure to hold the problem data
typedef struct {
    int N;                      // Number of inequalities
    int R;                      // Number of variables
    float* A_host;              // Coefficient matrix
    float* C_host;              // Known terms vector
    float* L_host;              // Lower bounds vector
    float* U_host;              // Upper bounds vector
    bool* IsRedundant_host;     // Redundancy flags
    float elapsed_time;         // Tempo end-to-end GPU (kernel + copia risultati) in ms
    float kernel_time;          // Tempo dei soli kernel (warm) in ms
    size_t memory_usage;     // GPU memory usage in bytes
} DataContainer;

#ifdef __cplusplus
extern "C" {
#endif

// Function for memory allocation on the host
bool allocateHostMemory(DataContainer* data);
// Function for freeing memory on the host
void freeHostMemory(DataContainer* data);
// Function to read input data from a file
bool readInputFromFile(const char* filename, DataContainer* data);
// Function to print the system of inequalities
void printSystem(const DataContainer* data, const char* title);
// Function to print the domain constraints
void printDomain(const DataContainer* data);
// Function to print summary
void printSummary(const DataContainer* data);

#ifdef __cplusplus
}
#endif

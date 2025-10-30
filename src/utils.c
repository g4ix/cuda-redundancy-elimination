#include "utils.h" 
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>

// Function for memory allocation on the host
bool allocateHostMemory(DataContainer* data) {
    if (data->N <= 0 || data->R <= 0) return false;
    
    data->A_host = (float*)malloc(data->N * data->R * sizeof(float));
    data->C_host = (float*)malloc(data->N * sizeof(float));
    data->L_host = (float*)malloc(data->R * sizeof(float));
    data->U_host = (float*)malloc(data->R * sizeof(float));
    data->IsRedundant_host = (bool*)malloc(data->N * sizeof(bool));

    // Check for successful allocation
    if (!data->A_host || !data->C_host || !data->L_host || !data->U_host || !data->IsRedundant_host) {
        fprintf(stderr, "Error: Memory allocation failed.\n");
        freeHostMemory(data); 
        return false;
    }
    return true;
}

// Function for freeing memory on the host
void freeHostMemory(DataContainer* data) {
    free(data->A_host);
    free(data->C_host);
    free(data->L_host);
    free(data->U_host);
    free(data->IsRedundant_host);
    
    // Set pointers to NULL after freeing
    data->A_host = NULL;
    data->C_host = NULL;
    data->L_host = NULL;
    data->U_host = NULL;
    data->IsRedundant_host = NULL;
}


// Function to read input data from a file
bool readInputFromFile(const char* filename, DataContainer* data) {
    FILE* inputFile = fopen(filename, "r");

    if (!inputFile) {
        fprintf(stderr, "Error: Unable to open input file: %s\n", filename);
        return false;
    }

    // 1. Read N and R
    if (fscanf(inputFile, "%d %d", &data->N, &data->R) != 2) {
        fprintf(stderr, "Error: Unable to read N and R from file %s.\n", filename);
        fclose(inputFile);
        return false;
    }

    // 2. Allocate memory after reading N and R
    if (!allocateHostMemory(data)) {
        fclose(inputFile);
        return false;
    }

    // 3. Read the coefficient matrix A and known terms vector C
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

    // 4. Read the domain constraints L and U
    for (int j = 0; j < data->R; ++j) {
        if (fscanf(inputFile, "%f %f", &data->L_host[j], &data->U_host[j]) != 2) {
            fprintf(stderr, "Error: Insufficient data for domain constraints for variable x%d in file %s.\n", j, filename);
            fclose(inputFile); freeHostMemory(data); return false;
        }
    }

    fclose(inputFile);
    return true;
}

// Function to print the system of inequalities
void printSystem(const DataContainer* data, const char* title) {
    printf("=== %s ===\n", title);
    printf("Number of inequalities: %d\n", data->N);
    printf("Number of variables: %d\n\n", data->R);

    for (int i = 0; i < data->N; ++i) {
        // If the inequality is flagged as redundant, skip and do not print it
        if (data->IsRedundant_host[i]) {
            continue;
        }

        // Print the index of the inequality
        printf("[%d] ", i);
        // Print the coefficients for the inequality
        for (int j = 0; j < data->R; ++j) {
            printf("%+10.2f·x_%-2d ", data->A_host[i * data->R + j], j);
        }
        // Print the known term for the inequality
        printf(" >= %+10.2f\n", data->C_host[i]);
    }
    printf("\n");
}

// Function to print only the domain constraints
void printDomain(const DataContainer* data) {
    printf("Domain constraints:\n");
    for (int j = 0; j < data->R; ++j) {
        printf("        L[%d] = %-10.2f <= x_%-2d <= %-10.2f = U[%d]\n", j, data->L_host[j], j, data->U_host[j], j);
    }
    printf("\n");
}

// Function to print a detailed summary of the results
void printSummary(const DataContainer* data, double gpu_time_used) {
    printf("===================\n\n");
    printf("=== FINAL NON-REDUNDANT SYSTEM ===\n\n");
    

    // Print only the non-redundant inequalities
    for (int i = 0; i < data->N; ++i) {
        if (!data->IsRedundant_host[i]) {
            printf("[%d] ", i);
            for (int j = 0; j < data->R; ++j) {
                printf("%+10.2f·x_%-2d ", data->A_host[i * data->R + j], j);
            }
            printf(" >= %+10.2f\n", data->C_host[i]);
        }
    }
    printf("\n\n");

    printf("=== SUMMARY ===\n\n");

    // Print the corresponding indices of redundant inequalities
    int redundant_count = 0;
    printf("Redundant inequalities indices: ");
    bool first = true;
    for (int i = 0; i < data->N; ++i) {
        if (data->IsRedundant_host[i]) {
            if (!first) {
                printf(", ");
            }
            printf("%d", i);
            first = false;
            redundant_count++;
        }
    }
    // If there are no redundant inequalities, print "None"
    if (redundant_count == 0) {
        printf("None");
    }
    printf("\n");


    printf("Total redundant inequalities: %d / %d\n", redundant_count, data->N);
    // TODO: spostare la logica del calcolo in cuda_solver.cu
    printf("Total elapsed time (GPU computation): %.3f ms\n", gpu_time_used * 1000.0);
    printf("GPU memory usage: %zu B (%d MB)\n", 
           data->gpu_memory_used, 
           (int)data->gpu_memory_used / (1024 * 1024));
}

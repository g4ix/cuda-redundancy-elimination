#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <time.h> 

#include "utils.h"
#include <time.h> 

// Dichiarazione della funzione CUDA che si trova in cuda_solver.cu
extern void launchCudaRedundancyCheck(const DataContainer* data);

// Funzione per stampare un riepilogo dettagliato dei risultati
void printSummary(const DataContainer* data, double gpu_time_used) {
    printf("===================\n\n");
    printf("=== Final Non-Redundant System ===\n\n");

    // 1. Stampa solo le disequazioni non ridondanti
    for (int i = 0; i < data->N; ++i) {
        if (!data->IsRedundant_host[i]) {
            printf("[%d] ", i);
            for (int j = 0; j < data->R; ++j) {
                printf("%+10.2f·x_%-2d ", data->A_host[i * data->R + j], j);
            }
            printf(" >= %+10.2f\n", data->C_host[i]);
        }
    }
    printf("\n");

    // 2. Elenca le disequazioni ridondanti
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
    if (redundant_count == 0) {
        printf("None");
    }
    printf("\n");

    printf("Total redundant inequalities: %d / %d\n", redundant_count, data->N);

    // 3. Stampa il tempo di esecuzione
    printf("Total elapsed time (GPU computation): %.3f ms\n", gpu_time_used * 1000.0);

    // 4. Stampa della memoria GPU utilizzata
    printf("GPU memory usage: %zu B (%d MB)\n", 
           data->gpu_memory_used, 
           (int)data->gpu_memory_used / (1024 * 1024));
}

int main(int argc, char *argv[]) {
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

    // Stampa il sistema di disequazioni iniziale
    printSystem(&data, "INPUT DATA");
    printDomain(&data);

    // --- 2. INIZIO BENCHMARK ---
    clock_t start, end;
    double gpu_time_used;

    start = clock(); // Avvia il timer

    // Esecuzione del calcolo su GPU
    launchCudaRedundancyCheck(&data);

    end = clock(); // Ferma il timer

    // Calcola il tempo
    gpu_time_used = ((double)(end - start)) / CLOCKS_PER_SEC;
    // --- FINE BENCHMARK ---

    // 3. Stampa del riepilogo
    printSummary(&data, gpu_time_used);

    // 4. Pulizia della memoria Host
    freeHostMemory(&data);

    return 0;
}

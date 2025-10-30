#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <time.h> 

#include "utils.h"
#include <time.h> 



// TODO: spostare in cuda_solver.cu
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

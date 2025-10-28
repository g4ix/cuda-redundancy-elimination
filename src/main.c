#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <time.h> 

// Definizione della struttura (invariata)
typedef struct {
    int N;
    int R;
    float* A_host;
    float* C_host;
    float* L_host;
    float* U_host;
    bool* IsRedundant_host;
} DataContainer;

// --- Dichiarazioni esterne (invariate) ---
extern bool allocateHostMemory(DataContainer* data);
extern void freeHostMemory(DataContainer* data);
extern bool readInputFromFile(const char* filename, DataContainer* data);
extern void launchCudaRedundancyCheck(const DataContainer* data);

// Funzione di stampa (invariata)
void printResults(const char* filename, const DataContainer* data) {
    printf("\n--- Results for %s ---\n", filename);
    int redundant_count = 0;
    for (int i = 0; i < data->N; ++i) {
        if (data->IsRedundant_host[i]) {
            redundant_count++;
        }
    }
    printf("Total redundant inequalities: %d / %d\n", redundant_count, data->N);
}

int main(int argc, char *argv[]) {
    if (argc < 2) {
        fprintf(stderr, "USAGE: %s <input_file_1> [<input_file_2> ...]\n", argv[0]);
        return 1; 
    }

    // Itera su tutti i file forniti
    for (int file_idx = 1; file_idx < argc; ++file_idx) {
        const char* current_filename = argv[file_idx];
        DataContainer data = {0}; 

        printf("\n======================================================\n");
        printf("Processing file: %s\n", current_filename);
        
        if (!readInputFromFile(current_filename, &data)) {
            continue; 
        }
        printf("Data loaded successfully (N=%d, R=%d)\n", data.N, data.R);
        
        // --- 2. INIZIO BENCHMARK ---
        clock_t start, end;
        double gpu_time_used;
        
        printf("Launching CUDA computation...\n");
        
        start = clock(); // Avvia il timer
        
        // Esecuzione del calcolo su GPU
        launchCudaRedundancyCheck(&data);
        
        end = clock(); // Ferma il timer
        
        printf("CUDA computation finished.\n");

        // Calcola e stampa il tempo
        gpu_time_used = ((double) (end - start)) / CLOCKS_PER_SEC;
        printf("\n>>> EXECUTION TIME: %f seconds <<<\n", gpu_time_used);
        // --- FINE BENCHMARK ---
        
        
        // 3. Stampa dei risultati
        printResults(current_filename, &data);

        // 4. Pulizia della memoria Host
        freeHostMemory(&data);
    }

    return 0;
}
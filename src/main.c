#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>

// Definizione della struttura per la gestione dei dati
typedef struct {
    int N; // Numero di disequazioni
    int R; // Numero di variabili
    int* A_host;
    int* C_host;
    int* L_host;
    int* U_host;
    bool* IsRedundant_host;
} DataContainer;

// --- Dichiarazioni esterne delle funzioni ---
extern bool allocateHostMemory(DataContainer* data);
extern void freeHostMemory(DataContainer* data);
extern bool readInputFromFile(const char* filename, DataContainer* data);

// Funzione implementata in cuda_solver.cu (Notare che è extern "C" in .cu per il C linker)
extern void launchCudaRedundancyCheck(const DataContainer* data);

// Funzione per stampare i risultati (I/O)
void printResults(const char* filename, const DataContainer* data) {
    printf("\n--- Risultati Analisi Ridondanza per %s ---\n", filename);
    int redundant_count = 0;
    for (int i = 0; i < data->N; ++i) {
        if (data->IsRedundant_host[i]) {
            redundant_count++;
        }
    }
    printf("Totale disequazioni ridondanti: %d su %d\n", redundant_count, data->N);
}

int main(int argc, char *argv[]) {
    if (argc < 2) {
        fprintf(stderr, "USO: %s <file_input_1> [<file_input_2> ...]\n", argv[0]);
        return 1; 
    }

    // Itera su tutti i file forniti
    for (int file_idx = 1; file_idx < argc; ++file_idx) {
        const char* current_filename = argv[file_idx];
        DataContainer data = {0}; // Inizializza tutti i membri a zero/NULL

        printf("\n======================================================\n");
        printf("Processing file: %s\n", current_filename);
        
        // 1. Legge il file e alloca la memoria Host
        if (!readInputFromFile(current_filename, &data)) {
            // La gestione dell'errore è in readInputFromFile
            continue; 
        }
        printf("Data loaded successfully (N=%d, R=%d)\n", data.N, data.R);
        
        // 2. Esecuzione del calcolo su GPU
        printf("Launching CUDA computation...\n");
        launchCudaRedundancyCheck(&data);
        printf("CUDA computation finished.\n");
        
        // 3. Stampa dei risultati
        printResults(current_filename, &data);

        // 4. Pulizia della memoria Host
        freeHostMemory(&data);
    }

    return 0;
}
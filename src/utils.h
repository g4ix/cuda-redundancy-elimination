#pragma once
#include <stdbool.h>
#include <stddef.h>

// Stuttura dati per contenere il sistema di disuguaglianze e i vincoli di dominio
typedef struct {
    int N;                      // Numero di disuguaglianze
    int R;                      // Numero di variabili
    float* A_host;              // Matrice dei coefficienti delle disuguaglianze
    float* C_host;              // Termini noti delle disuguaglianze
    float* L_host;              // Vettore dei vincoli inferiori
    float* U_host;              // Vettore dei vincoli superiori
    bool* IsRedundant_host;     // Vettore booleano per indicare se una disuguaglianza è ridondante
    float elapsed_time;         // Tempo end-to-end GPU (kernel + copia risultati) in ms
    float kernel_time;          // Tempo dei soli kernel (warm) in ms
    float domain_time;          // Tempo del solo kernel dominio (warm) in ms
    size_t memory_usage;        // Utilizzo della memoria della GPU in bytes
} DataContainer;

#ifdef __cplusplus
extern "C" {
#endif

// Funzione per allocare memoria sul device
bool allocateHostMemory(DataContainer* data);
// Funnzione per liberare la memoria allocata sul device
void freeHostMemory(DataContainer* data);
// Funzione per leggere i dati di input da un file
bool readInputFromFile(const char* filename, DataContainer* data);
// Funzione per stampare il sistema di disuguaglianze
void printSystem(const DataContainer* data, const char* title);
// Funzione per stampare i vincoli di dominio
void printDomain(const DataContainer* data);
// Funzione per stampare un riepilogo dei risultati
void printSummary(const DataContainer* data);

#ifdef __cplusplus
}
#endif

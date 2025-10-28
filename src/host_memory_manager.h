#pragma once
#include <stdbool.h>

// Definizione della struttura (deve essere inclusa in .c e .cu)
typedef struct {
    int N; 
    int R; 
    float* A_host;
    float* C_host;
    float* L_host;
    float* U_host;
    bool* IsRedundant_host;
} DataContainer;

// Dichiarazioni delle funzioni C
// (L'uso di 'extern' qui è opzionale ma chiarisce l'intento)
extern bool allocateHostMemory(DataContainer* data);
extern void freeHostMemory(DataContainer* data);
extern bool readInputFromFile(const char* filename, DataContainer* data);
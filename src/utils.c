#include "utils.h" 
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>

// Funzione Helper: Alloca la memoria Host
bool allocateHostMemory(DataContainer* data) {
    if (data->N <= 0 || data->R <= 0) return false;
    
    // Utilizza malloc per le allocazioni C
    data->A_host = (float*)malloc(data->N * data->R * sizeof(float));
    data->C_host = (float*)malloc(data->N * sizeof(float));
    data->L_host = (float*)malloc(data->R * sizeof(float));
    data->U_host = (float*)malloc(data->R * sizeof(float));
    data->IsRedundant_host = (bool*)malloc(data->N * sizeof(bool));

    if (!data->A_host || !data->C_host || !data->L_host || !data->U_host || !data->IsRedundant_host) {
        fprintf(stderr, "ERRORE: Allocazione memoria Host fallita.\n");
        freeHostMemory(data); // Pulisce ciò che è stato allocato
        return false;
    }
    return true;
}

// Funzione Helper: Libera la memoria Host
void freeHostMemory(DataContainer* data) {
    free(data->A_host);
    free(data->C_host);
    free(data->L_host);
    free(data->U_host);
    free(data->IsRedundant_host);
    
    // Resetta i puntatori a NULL
    data->A_host = NULL;
    data->C_host = NULL;
    data->L_host = NULL;
    data->U_host = NULL;
    data->IsRedundant_host = NULL;
}


// Implementazione della lettura input
bool readInputFromFile(const char* filename, DataContainer* data) {
    FILE* inputFile = fopen(filename, "r");

    if (!inputFile) {
        fprintf(stderr, "ERRORE: Impossibile aprire il file di input: %s\n", filename);
        return false;
    }

    // 1. Legge N e R
    if (fscanf(inputFile, "%d %d", &data->N, &data->R) != 2) {
        fprintf(stderr, "ERRORE: Impossibile leggere N e R dal file %s.\n", filename);
        fclose(inputFile);
        return false;
    }

    // 2. Alloca la memoria dopo aver letto N e R
    if (!allocateHostMemory(data)) {
        fclose(inputFile);
        return false;
    }

    // 3. Legge la matrice A e i termini noti C
    for (int i = 0; i < data->N; ++i) {
        for (int j = 0; j < data->R; ++j) {
            if (fscanf(inputFile, "%f", &data->A_host[i * data->R + j]) != 1) {
                fprintf(stderr, "ERRORE: Dati insufficienti per A nel file %s.\n", filename);
                fclose(inputFile); freeHostMemory(data); return false;
            }
        }
        if (fscanf(inputFile, "%f", &data->C_host[i]) != 1) {
            fprintf(stderr, "ERRORE: Termine noto mancante per la disequazione %d nel file %s.\n", i, filename);
            fclose(inputFile); freeHostMemory(data); return false;
        }
    }

    // 4. Legge i vincoli di dominio L e U
    for (int j = 0; j < data->R; ++j) {
        if (fscanf(inputFile, "%f %f", &data->L_host[j], &data->U_host[j]) != 2) {
            fprintf(stderr, "ERRORE: Dati insufficienti per i vincoli di dominio per la variabile x%d nel file %s.\n", j, filename);
            fclose(inputFile); freeHostMemory(data); return false;
        }
    }

    fclose(inputFile);
    return true;
}

// Funzione per stampare il sistema di disequazioni (senza dominio)
void printSystem(const DataContainer* data, const char* title) {
    printf("=== %s ===\n", title);
    printf("Number of inequalities: %d\n", data->N);
    printf("Number of variables: %d\n\n", data->R);

    for (int i = 0; i < data->N; ++i) {
        // Salta la stampa se la disequazione è contrassegnata come ridondante
        if (data->IsRedundant_host[i]) {
            continue;
        }

        printf("[%d] ", i);
        for (int j = 0; j < data->R; ++j) {
            printf("%+10.2f·x_%-2d ", data->A_host[i * data->R + j], j);
        }
        printf(" >= %+10.2f\n", data->C_host[i]);
    }
    printf("\n");
}

// Funzione per stampare solo i vincoli di dominio
void printDomain(const DataContainer* data) {
    printf("Domain constraints:\n");
    for (int j = 0; j < data->R; ++j) {
        printf("        L[%d] = %-10.2f <= x_%-2d <= %-10.2f = U[%d]\n", j, data->L_host[j], j, data->U_host[j], j);
    }
    printf("\n");
}
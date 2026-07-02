#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "utils.h"

// Impostazioni per il kernel principale
#define BLOCK_DIM 16

// Impostazioni per il kernel di ridondanza rispetto al dominio.
// 32 = un warp intero: serve alla versione con warp shuffle (__shfl opera
// dentro il warp) e, rispetto ai 16 thread di prima, elimina lo spreco di
// mezzo warp (occupancy). Le due versioni della riduzione usano lo stesso
// numero di thread, così l'unica variabile del confronto è la tecnica.
#define DOMAIN_BLOCK_DIM 32

// Impostazioni per il kernel di trasposizione
#define TILE_DIM 32
#define BLOCK_ROWS 8

// Selezione della versione del kernel dominio a tempo di compilazione.
// Compila con -DUSE_SHFL_REDUCTION per usare la riduzione con warp shuffle;
// senza la macro si usa la riduzione classica in shared memory.
#ifdef USE_SHFL_REDUCTION
    #define DOMAIN_KERNEL   DomainRedundancyKernelShfl
    #define REDUCTION_NAME  "warp shuffle (__shfl_down_sync)"
#else
    #define DOMAIN_KERNEL   DomainRedundancyKernel
    #define REDUCTION_NAME  "shared memory (sequential addressing)"
#endif

// Macro per controllare gli errori CUDA
#define CUDA_CHECK(call) { \
    cudaError err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA Error: %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
}

// =======================================================================
// Kernel CUDA per la trasposizione della matrice
// La matrice A viene letta per colonne nel kernel pairwise successivo.
// Senza trasposizione, gli accessi sarebbero non coalescenti, con la 
// trasposizione diventano coalescenti, riducendo il costo degli accessi
// alla memoria globale.
//
// Tecnica chiave: tiling in shared memory con padding (+1 colonna) 
// per evitare i bank conflict.
// ========================================================================
__global__ void transposeCoalesced(float *odata, const float *idata, int width, int height) {
    // Tile 32x32 in Shared Memory con una colonna di padding extra
    // Il padding (indice 33 invece di 32) elimina i bank conflicts quando tutti i 32
    // thread di un warp accedono a colonne diverse della stessa riga
    __shared__ float tile[TILE_DIM][TILE_DIM + 1];

    // Coordinate globali: quali celle della matrice originale leggiamo
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    // Leggiamo dalla memoria globale in modo coalescente
    // (thread contigui leggono celle contigue di memoria)
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < width && (y + j) < height) {
            tile[threadIdx.y + j][threadIdx.x] = idata[(y + j) * width + x];
        }
    }

    // __syncthreads() sincronizza i threads, in modo che tutti i thread finiscano di leggere
    // prima che uno cominci a scrivere nello stesso tile in memoria condivisa
    __syncthreads();

    // Invertiamo le coordinate del blocco (blockIdx.x e blockIdx.y) per fare la trasposizione
    x = blockIdx.y * TILE_DIM + threadIdx.x;  
    y = blockIdx.x * TILE_DIM + threadIdx.y;

    // Scriviamo sulla memoria globale trasponendo gli indici di lettura dal tile
    // Leggiamo tile[tx][ty+j] ma scriviamo in (y+j, x) invece di (y, x)
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < height && (y + j) < width) {
            odata[(y + j) * height + x] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

// ============================================================================
// Kernel CUDA per rilevare ridondanza rispetto al dominio 
// Per ogni vincolo i, calcola il minimo di (A_i·x) sul dominio [l,u].
// Se min >= c_i, allora il vincolo è già garantito dai bounds → ridondante.
// 
// Ogni blocco elabora un vincolo.
// I BLOCK_DIM thread collaborano per ridurre le R variabili.
// ============================================================================
__global__ void DomainRedundancyKernel(const float* __restrict__ A_transposed_dev,
                                       const float* __restrict__ C_dev,
                                       const float* __restrict__ L_dev,
                                       const float* __restrict__ U_dev,
                                       bool* __restrict__ IsRedundant_dev,
                                       int N, int R) {
    int i = blockIdx.x;  // Vincolo elaborato da questo blocco
    if (i >= N) return;

    int tx = threadIdx.x;  // Indice locale del thread

    // ---  SHARED MEMORY PER PARALLEL REDUCTION ---
    __shared__ float s_partial[DOMAIN_BLOCK_DIM];

    // --- FASE 1: Accumulo parziale ---
    // Ogni thread somma i contributi di R/DOMAIN_BLOCK_DIM variabili.
    // NB: la lettura di A^T qui e' non coalescente (colonna i, stride N);
    // la trasposizione serve al kernel pairwise, non a questo kernel.
    float local_sum = 0.0f;

    #pragma unroll 4
    for (int k = tx; k < R; k += DOMAIN_BLOCK_DIM) {
        // Leggiamo A[k][i] dalla matrice trasposta, in modo non coalescente.
        float a_ik = A_transposed_dev[k * N + i];

        // Calcolo del minimo contributo per questa variabile sul dominio [l,u]
        // "contributo" qui significa la quantità che la variabile x_k aggiunge
        // al lato sinistro del vincolo i: a_ik * x_k. Poiché x_k può variare
        // nell'intervallo [l_k, u_k], scegliamo il valore di x_k che minimizza
        // a_ik * x_k (l_k se a_ik>0, u_k se a_ik<0). Il risultato è il contributo
        // minimo di x_k al vincolo i.
        float contribution;
        if (a_ik > 0.0f) {
            contribution = a_ik * L_dev[k];  // a_ik > 0: minimo in x_k = l_k
        } else if (a_ik < 0.0f) {
            contribution = a_ik * U_dev[k];  // a_ik < 0: minimo in x_k = u_k
        } else {
            contribution = 0.0f;
        }

        local_sum += contribution;
    }

    // Scrivi il risultato parziale in shared memory
    s_partial[tx] = local_sum;
    __syncthreads();

    // --- FASE 2: PARALLEL REDUCTION ---
    // Ottimizzazione tramite sequential addressing: 
    // Ad ogni iterazione il numero di thread attivi e lo stride si dimezzano.
    // Questo compatta i dati nella prima parte dei banchi di memoria,
    // eliminando completamente i bank conflicts in shared memory.
    // Stride: DOMAIN_BLOCK_DIM/2, DOMAIN_BLOCK_DIM/4, ..., 1
    #pragma unroll
    for (int stride = DOMAIN_BLOCK_DIM / 2; stride >= 1; stride /= 2) {
        if (tx < stride) {
            s_partial[tx] += s_partial[tx + stride];
        }
        __syncthreads();
    }

    // --- FASE 3: SCRITTURA RISULTATO ---
    // Solo il thread 0 accede al risultato finale
    if (tx == 0) {
        float min_value = s_partial[0];
        // Se il minimo è >= c_i, il vincolo è ridondante (garantito dal dominio)
        if (min_value >= C_dev[i]) {
            IsRedundant_dev[i] = true;
        }
    }
}

// ============================================================================
// VARIANTE della ridondanza rispetto al dominio con WARP SHUFFLE.
// Stessa logica del kernel precedente, ma la riduzione dei contributi parziali
// avviene interamente nei registri del warp con __shfl_down_sync, senza shared
// memory e senza __syncthreads.
//
// Requisito: il blocco deve essere un singolo warp (DOMAIN_BLOCK_DIM == 32),
// così tutte le 32 lane sono attive e la maschera 0xffffffff è corretta. I
// thread con tx >= R non entrano nel ciclo e mantengono local_sum = 0, quindi
// partecipano alla riduzione senza alterare la somma.
//
// Pattern CUDA: warp-level reduction (warpReduceSum), vedi slide 03_CUDAg.
// ============================================================================
__global__ void DomainRedundancyKernelShfl(const float* __restrict__ A_transposed_dev,
                                           const float* __restrict__ C_dev,
                                           const float* __restrict__ L_dev,
                                           const float* __restrict__ U_dev,
                                           bool* __restrict__ IsRedundant_dev,
                                           int N, int R) {
    int i = blockIdx.x;  // Vincolo elaborato da questo blocco
    if (i >= N) return;

    int tx = threadIdx.x;  // Indice locale del thread (0..31)

    // --- FASE 1: ogni thread somma i contributi di R/DOMAIN_BLOCK_DIM variabili ---
    float local_sum = 0.0f;

    #pragma unroll 4
    for (int k = tx; k < R; k += DOMAIN_BLOCK_DIM) {
        float a_ik = A_transposed_dev[k * N + i];

        // Contributo minimo di x_k sul dominio [l_k, u_k]:
        // l_k se a_ik>0, u_k se a_ik<0 (come nella versione shared memory)
        float contribution;
        if (a_ik > 0.0f) {
            contribution = a_ik * L_dev[k];
        } else if (a_ik < 0.0f) {
            contribution = a_ik * U_dev[k];
        } else {
            contribution = 0.0f;
        }

        local_sum += contribution;
    }

    // --- FASE 2: WARP REDUCTION ---
    // Ad ogni passo ogni thread somma al proprio valore quello del thread a
    // distanza 'offset' (piu' in alto nel warp). Dopo log2(32)=5 passi il
    // thread 0 (lane 0) contiene la somma totale. Nessuna shared memory,
    // nessuna barriera: lo shuffle e' sincrono all'interno del warp.
    #pragma unroll
    for (int offset = DOMAIN_BLOCK_DIM / 2; offset >= 1; offset >>= 1) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
    }

    // --- FASE 3: SCRITTURA RISULTATO ---
    if (tx == 0 && local_sum >= C_dev[i]) {
        IsRedundant_dev[i] = true;
    }
}

// ============================================================================
// Kernel CUDA per rilevare ridondanza tra disequazioni
__global__ void InequalityKernelShared(const float* __restrict__ A_transposed_dev, 
                                       const float* __restrict__ C_dev, 
                                       const float* __restrict__ L_dev, 
                                       const float* __restrict__ U_dev,
                                       bool* __restrict__ IsRedundant_dev, 
                                       int N, int R) {
    // Coordinate locali del thread all'interno del blocco
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Coordinate globali: 'j' è la disequazione candidata alla ridondanza (quella che
    // potrebbe essere marcata), 'i' è il vincolo di riferimento che la potrebbe implicare
    int i = blockIdx.x * BLOCK_DIM + tx;
    int j = blockIdx.y * BLOCK_DIM + ty;

    // --- DICHIARAZIONE SHARED MEMORY ---
    // Non usiamo il padding qui perché:
    // 1. I thread leggono s_A_i lungo 'tx' (accesso contiguo in riga -> NO bank conflict)
    // 2. I thread leggono s_A_j lungo 'ty' (lettura in broadcast per tutto il warp -> NO bank conflict)
    __shared__ float s_L[BLOCK_DIM];
    __shared__ float s_U[BLOCK_DIM];
    __shared__ float s_A_i[BLOCK_DIM][BLOCK_DIM];
    __shared__ float s_A_j[BLOCK_DIM][BLOCK_DIM];

    float M = 0.0f;       // min su [l,u] di (A_j - A_i)·x  -> serve a verificare se D_j è implicata da D_i
    float M_rev = 0.0f;   // min su [l,u] di (A_i - A_j)·x  -> implicazione inversa, per gestire i vincoli mutuamente implicati (duplicati)
    float Delta = 0.0f;

    // Controllo per non uscire dai limiti della matrice e ignorare la diagonale (i == j)
    bool valid = (i < N && j < N && i != j);

    if (valid) {
        Delta = C_dev[j] - C_dev[i];
    }

    // Calcoliamo quanti tile servono per coprire tutte le R variabili
    int numTiles = (R + BLOCK_DIM - 1) / BLOCK_DIM;

    // Ciclo sui tile
    for (int t = 0; t < numTiles; t++) {
        
        // Carichiamo L e U (Vettori 1D). Facciamo lavorare solo la prima riga di thread (ty == 0)
        int k_global_1D = t * BLOCK_DIM + tx;
        if (ty == 0 && k_global_1D < R) {
            s_L[tx] = L_dev[k_global_1D];
            s_U[tx] = U_dev[k_global_1D];
        }

        // Indice k globale per leggere la matrice 2D
        int k_global_2D = t * BLOCK_DIM + ty;

        // Caricamento del tile per la riga 'i'. 
        // L'indice col_i usa 'tx' per garantire una lettura coalesced dalla memoria globale
        int col_i = blockIdx.x * BLOCK_DIM + tx;
        if (k_global_2D < R && col_i < N) {
            // Leggiamo la matrice trasposta indicizzata per [k][i]
            s_A_i[ty][tx] = A_transposed_dev[k_global_2D * N + col_i];
        }

        // Caricamento del tile per la riga 'j'.
        // Anche qui l'indice col_j usa 'tx' per la coalescenza
        int col_j = blockIdx.y * BLOCK_DIM + tx; 
        if (k_global_2D < R && col_j < N) {
            s_A_j[ty][tx] = A_transposed_dev[k_global_2D * N + col_j];
        }

        // Sincronizziamo il blocco per assicurarci che tutto il tile 
        // sia caricato in Shared Memory prima di iniziare a usarlo
        __syncthreads();

        if (valid) {
            // Calcoliamo il limite per l'ultimo tile (se R non è multiplo di BLOCK_DIM)
            int k_max = min(BLOCK_DIM, R - t * BLOCK_DIM);
            
            // Diciamo al compilatore di "srotolare" questo ciclo 
            // per azzerare l'overhead delle istruzioni di salto
            #pragma unroll
            for (int k_local = 0; k_local < k_max; k_local++) {
                
                // Letture dalla Shared Memory
                float a_ik = s_A_i[k_local][tx];
                float a_jk = s_A_j[k_local][ty]; 
                float d_k = a_jk - a_ik;

                if (d_k > 0) {
                    M     += d_k * s_L[k_local];   // d_k * l_k
                    M_rev -= d_k * s_U[k_local];   // (-d_k) * u_k
                } else if (d_k < 0) {
                    M     += d_k * s_U[k_local];   // d_k * u_k
                    M_rev -= d_k * s_L[k_local];   // (-d_k) * l_k
                }
            }
        }

        // Sincronizziamo il blocco prima che il ciclo ricominci 
        // per non sovrascrivere la Shared Memory mentre alcuni thread stanno ancora calcolando
        __syncthreads();
    }

    // --- 3. SCRITTURA RISULTATO FINALE ---
    // D_j è implicata da D_i quando M >= Delta.
    // ATTENZIONE ai duplicati: se i e j si implicano a vicenda (vincoli identici o
    // equivalenti nel dominio) la condizione vale in entrambe le direzioni e, senza
    // accorgimenti, verrebbero eliminati tutti e due. In caso di implicazione mutua
    // marchiamo come ridondante solo l'indice maggiore, conservandone sempre uno.
    if (valid && M >= Delta) {
        bool reverse_implies = (M_rev >= -Delta); // D_i implicata da D_j (Delta_ji = c_i - c_j = -Delta)
        if (!reverse_implies || j > i) {
            IsRedundant_dev[j] = true; // Race condition benigna
        }
    }
}

int main(int argc, char *argv[]) {
    float total_runtime = 0.0f;
    size_t max_memory_usage = 0;

    if (argc != 2) {
        fprintf(stderr, "USAGE: %s <input_file>\n", argv[0]);
        return 1;
    }

    const char* current_filename = argv[1];
    DataContainer data = {0};

    // Leggiamo i dati
    if (!readInputFromFile(current_filename, &data)) {
        fprintf(stderr, "Failed to read input from %s\n", current_filename);
        return 1;
    }

    printSystem(&data, "INPUT DATA");
    printDomain(&data);

    // Indica quale variante del kernel dominio e' compilata (utile nei benchmark)
    printf("Domain reduction: %s\n\n", REDUCTION_NAME);

    int N = data.N;
    int R = data.R;
    
    // Puntatori per la GPU
    float *A_original_dev, *A_transposed_dev, *C_dev, *L_dev, *U_dev;
    bool *IsRedundant_dev;
    
    // Inizializziamo il contesto CUDA fuori, perchè il costo (una tantum) di
    // inizializzazione del contesto non deve essere conteggiato nei tempi riportati.
    CUDA_CHECK(cudaFree(0));

    cudaEvent_t startAll, stopAll, startK, stopK, startDom, stopDom;
    CUDA_CHECK(cudaEventCreate(&startAll));
    CUDA_CHECK(cudaEventCreate(&stopAll));
    CUDA_CHECK(cudaEventCreate(&startK));
    CUDA_CHECK(cudaEventCreate(&stopK));
    // Eventi dedicati per cronometrare il SOLO kernel dominio (ablation shfl)
    CUDA_CHECK(cudaEventCreate(&startDom));
    CUDA_CHECK(cudaEventCreate(&stopDom));

    // --- ALLOCAZIONE MEMORIA GPU ---
    CUDA_CHECK(cudaMalloc((void**)&A_original_dev, N * R * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&A_transposed_dev, N * R * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&C_dev, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&L_dev, R * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&U_dev, R * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&IsRedundant_dev, N * sizeof(bool)));

    // Azzeriamo l'array dei booleani sulla GPU per evitare falsi positivi
    CUDA_CHECK(cudaMemset(IsRedundant_dev, 0, N * sizeof(bool)));

    // Calcolo memoria usata (consideriamo il picco massimo, cioè prima di liberare A_original_dev)
    max_memory_usage = (N * R * sizeof(float) * 2) + // A_original + A_transposed
                       (N * sizeof(float)) +         // C
                       (R * sizeof(float) * 2) +     // L + U
                       (N * sizeof(bool));           // IsRedundant
    data.memory_usage = max_memory_usage;

    // --- TRASFERIMENTO DATI HOST -> DEVICE ---
    // Copiamo la matrice A originale che abbiamo appena letto dal file
    CUDA_CHECK(cudaMemcpy(A_original_dev, data.A_host, N * R * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(C_dev, data.C_host, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(L_dev, data.L_host, R * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(U_dev, data.U_host, R * sizeof(float), cudaMemcpyHostToDevice));

    // --- CONFIGURAZIONI DI LANCIO DEI KERNEL ---
    // Trasposizione: la matrice originale ha N righe e R colonne 
    dim3 dimBlockTrans(TILE_DIM, BLOCK_ROWS);
    dim3 dimGridTrans((R + TILE_DIM - 1) / TILE_DIM, (N + TILE_DIM - 1) / TILE_DIM);
    // Domain redundancy (Parallel Reduction): 1 blocco per vincolo.
    // DOMAIN_BLOCK_DIM = 32 (un warp): richiesto dalla variante warp shuffle e
    // usato anche dalla versione shared memory per un confronto equo.
    dim3 blockDomain(DOMAIN_BLOCK_DIM);
    dim3 gridDomain(N);
    // Pairwise: griglia 2D su tutte le coppie (i, j)
    dim3 block1(BLOCK_DIM, BLOCK_DIM);
    dim3 grid1((N + BLOCK_DIM - 1) / BLOCK_DIM, (N + BLOCK_DIM - 1) / BLOCK_DIM);

    // --- WARM-UP ---
    // Un primo passaggio completo porta la GPU a regime (frequenze di boost) e
    // scalda le cache, così la misura vera non risente del cold start.
    transposeCoalesced<<<dimGridTrans, dimBlockTrans>>>(A_transposed_dev, A_original_dev, R, N);
    DOMAIN_KERNEL<<<gridDomain, blockDomain>>>(A_transposed_dev, C_dev, L_dev, U_dev, IsRedundant_dev, N, R);
    InequalityKernelShared<<<grid1, block1>>>(A_transposed_dev, C_dev, L_dev, U_dev, IsRedundant_dev, N, R);
    CUDA_CHECK(cudaDeviceSynchronize());
    // Il warm-up ha scritto i flag: li azzeriamo prima della misura vera.
    CUDA_CHECK(cudaMemset(IsRedundant_dev, 0, N * sizeof(bool)));

    // ===================== MISURAZIONE =====================
    CUDA_CHECK(cudaEventRecord(startAll));

    // --- Tempo dei SOLI kernel ---
    CUDA_CHECK(cudaEventRecord(startK));
    transposeCoalesced<<<dimGridTrans, dimBlockTrans>>>(A_transposed_dev, A_original_dev, R, N);
    CUDA_CHECK(cudaGetLastError());
    // Cronometriamo il solo kernel dominio: qui la differenza shared-vs-shfl e' visibile
    CUDA_CHECK(cudaEventRecord(startDom));
    DOMAIN_KERNEL<<<gridDomain, blockDomain>>>(A_transposed_dev, C_dev, L_dev, U_dev, IsRedundant_dev, N, R);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stopDom));
    InequalityKernelShared<<<grid1, block1>>>(A_transposed_dev, C_dev, L_dev, U_dev, IsRedundant_dev, N, R);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stopK));

    // --- Recupero risultati DEVICE -> HOST ---
    CUDA_CHECK(cudaMemcpy(data.IsRedundant_host, IsRedundant_dev, N * sizeof(bool), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventRecord(stopAll));
    CUDA_CHECK(cudaEventSynchronize(stopAll));

    // ===================== FINE MISURAZIONE =====================

    // kernel_time = solo i 3 kernel ; total = kernel + copia risultati
    float kernel_runtime = 0.0f;
    float domain_runtime = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_runtime, startK, stopK));
    CUDA_CHECK(cudaEventElapsedTime(&domain_runtime, startDom, stopDom));
    CUDA_CHECK(cudaEventElapsedTime(&total_runtime, startAll, stopAll));
    data.kernel_time = kernel_runtime;
    data.domain_time = domain_runtime;
    data.elapsed_time = total_runtime;

    // --- PULIZIA FINALE ---
    CUDA_CHECK(cudaFree(A_original_dev));
    CUDA_CHECK(cudaFree(A_transposed_dev));
    CUDA_CHECK(cudaFree(C_dev));
    CUDA_CHECK(cudaFree(L_dev));
    CUDA_CHECK(cudaFree(U_dev));
    CUDA_CHECK(cudaFree(IsRedundant_dev));

    CUDA_CHECK(cudaEventDestroy(startAll));
    CUDA_CHECK(cudaEventDestroy(stopAll));
    CUDA_CHECK(cudaEventDestroy(startK));
    CUDA_CHECK(cudaEventDestroy(stopK));
    CUDA_CHECK(cudaEventDestroy(startDom));
    CUDA_CHECK(cudaEventDestroy(stopDom));

    // Stampa il riepilogo e libera la memoria sulla CPU
    printSummary(&data);
    freeHostMemory(&data);

    return 0;
}
* uso la trasposta della matrice A (slide h_09_GPU) vedere che è da eliminare il bank conflict aggiungendo un padding, una colonna in più nella shared memory. (__shared__ float tile[TILE_DIM][TILE_DIM+1];)

#define TILE_DIM 32
#define BLOCK_ROWS 8

__global__ void transposeCoalesced(float *odata, const float *idata, int width, int height) {
    // 1. Shared Memory con PADDING (+1 colonna) per eliminare i Bank Conflict
    __shared__ float tile[TILE_DIM][TILE_DIM + 1];

    // Coordinate globali per la LETTURA (dalla matrice originale)
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    // 2. Lettura COALESCENTE dalla Global Memory e scrittura in Shared Memory
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < width && (y + j) < height) {
            // threadIdx.x varia contiguamente -> accesso in riga a 'tile' -> NO bank conflict
            tile[threadIdx.y + j][threadIdx.x] = idata[(y + j) * width + x];
        }
    }

    // 3. Sincronizzazione FONDAMENTALE
    __syncthreads(); 

    // Coordinate globali per la SCRITTURA (nella matrice trasposta)
    // NOTA: Scambiamo blockIdx.x e blockIdx.y per posizionare il "blocco" trasposto!
    int x_trans = blockIdx.y * TILE_DIM + threadIdx.x;
    int y_trans = blockIdx.x * TILE_DIM + threadIdx.y;

    // 4. Scrittura COALESCENTE in Global Memory leggendo dalla Shared Memory
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x_trans < height && (y_trans + j) < width) {
            // NOTA: Scambiamo gli indici threadIdx.x e (threadIdx.y + j) per leggere la colonna.
            // GRAZIE AL PADDING (+1), threadIdx.x che varia non causa Bank Conflict!
            odata[(y_trans + j) * height + x_trans] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

* shared memory perchè ora nel ciclo for(int k = 0; k < R; k++)
ogni thread accede ai valori di L, U, e della matrice A. Avevo blocchi 16x16, quindi 256 thread accedono agli stessi valori 
 => shared memory per L, U, e A

__global__ void InequalityKernelShared(float* A_transposed_dev, float* C_dev, float* L_dev, float* U_dev,
                                       bool* IsRedundant_dev, int N, int R) {
    // ... setup degli indici (tx, ty, i, j) ...

    // QUESTA è la Shared Memory di QUESTO kernel
    __shared__ float s_L[BLOCK_DIM];
    __shared__ float s_U[BLOCK_DIM];
    __shared__ float s_A_i[BLOCK_DIM][BLOCK_DIM]; // Nessun padding qui, leggiamo diversamente!
    __shared__ float s_A_j[BLOCK_DIM][BLOCK_DIM];

    // ... calcolo Delta ...

    int numTiles = (R + BLOCK_DIM - 1) / BLOCK_DIM;

    for (int t = 0; t < numTiles; t++) {
        // --- SHARING DI L e U ---
        // I vettori L e U sono lunghi R. Ne carichiamo un pezzettino di lunghezza BLOCK_DIM.
        // Usiamo solo la prima riga di thread (ty == 0) per non far fare a tutti lo stesso lavoro.
        int k_global_1D = t * BLOCK_DIM + tx;
        if (ty == 0 && k_global_1D < R) {
            s_L[tx] = L_dev[k_global_1D];
            s_U[tx] = U_dev[k_global_1D];
        }

        // --- SHARING DI A_i e A_j ---
        // Ora leggiamo dalla Global Memory la matrice GIA' TRASPOSTA
        int k_global_2D = t * BLOCK_DIM + ty;

        // Carichiamo il tile per A_i
        int col_i = blockIdx.x * BLOCK_DIM + tx;
        if (k_global_2D < R && col_i < N) {
            s_A_i[ty][tx] = A_transposed_dev[k_global_2D * N + col_i];
        }

        // Carichiamo il tile per A_j
        int col_j = blockIdx.y * BLOCK_DIM + tx; 
        if (k_global_2D < R && col_j < N) {
            s_A_j[ty][tx] = A_transposed_dev[k_global_2D * N + col_j];
        }

        // FONDAMENTALE: Aspettiamo che tutti i thread abbiano finito di copiare L, U, A_i e A_j 
        // dalla Global alla Shared Memory prima di iniziare i calcoli.
        __syncthreads();

        // --- FASE DI CALCOLO ---
        // Qui dentro usiamo SOLO s_L, s_U, s_A_i, s_A_j (velocissimi!)
        // ... ciclo for (int k_local = 0; ...) ...

        __syncthreads(); // Aspettiamo che tutti abbiano finito i calcoli prima di caricare il prossimo Tile
    }
    // ... scrittura risultato finale ...
}


* usare #pragma unroll prima del ciclo for(int k_local = 0; k_local < BLOCK_DIM; k_local++) (lo abbiamo fatto). Questo permette al compilatore di "srotolare" il ciclo, eliminando l'overhead del controllo del ciclo.

...
#pragma unroll
for (int k_local = 0; k_local < k_max; k_local++) {...}
...

* usare cudaMallocHost invece di malloc e calloc (e cudaFreeHost invece di free) per allocare la memoria host. Questo permette di avere una memoria "pinned" che è più veloce da trasferire tra host e device. Farlo in utils.cu, nelle funzioni allocateHostMemory e freeHostMemory.

#include <cuda_runtime.h> // Aggiungi questo in cima per le funzioni CUDA
#include <string.h>       // Per usare memset

// Funzione per l'allocazione della memoria Pinned sull'host
bool allocateHostMemory(DataContainer* data) {
    if (data->N <= 0 || data->R <= 0) return false;
    
    // Usiamo cudaMallocHost al posto di malloc per memoria Page-Locked (Pinned)
    cudaError_t err1 = cudaMallocHost((void**)&data->A_host, data->N * data->R * sizeof(float));
    cudaError_t err2 = cudaMallocHost((void**)&data->C_host, data->N * sizeof(float));
    cudaError_t err3 = cudaMallocHost((void**)&data->L_host, data->R * sizeof(float));
    cudaError_t err4 = cudaMallocHost((void**)&data->U_host, data->R * sizeof(float));
    cudaError_t err5 = cudaMallocHost((void**)&data->IsRedundant_host, data->N * sizeof(bool));

    // Controllo per il successo dell'allocazione
    if (err1 != cudaSuccess || err2 != cudaSuccess || err3 != cudaSuccess || 
        err4 != cudaSuccess || err5 != cudaSuccess) {
        fprintf(stderr, "Error: Pinned Memory allocation failed.\n");
        freeHostMemory(data); 
        return false;
    }

    // Emuliamo il comportamento di "calloc" azzerando la memoria allocata
    memset(data->IsRedundant_host, 0, data->N * sizeof(bool));

    return true;
}

// Funzione per liberare la memoria Pinned sull'host
void freeHostMemory(DataContainer* data) {
    // Sostituiamo free() con cudaFreeHost()
    if (data->A_host) cudaFreeHost(data->A_host);
    if (data->C_host) cudaFreeHost(data->C_host);
    if (data->L_host) cudaFreeHost(data->L_host);
    if (data->U_host) cudaFreeHost(data->U_host);
    if (data->IsRedundant_host) cudaFreeHost(data->IsRedundant_host);
    
    data->A_host = NULL;
    data->C_host = NULL;
    data->L_host = NULL;
    data->U_host = NULL;
    data->IsRedundant_host = NULL;
}

* fare test empirici per BLOCK_DIM = 16, 32 per vedere quale dà le migliori prestazioni. In generale, BLOCK_DIM = 32 è spesso una buona scelta per sfruttare al meglio la GPU, ma dipende dalle dimensioni della matrice e dall'occupazione della GPU.
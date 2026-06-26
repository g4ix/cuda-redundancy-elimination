# Domain Redundancy Kernel — Parallel Reduction Pattern

## 📚 Contesto Pedagogico

Questo documento spiega il nuovo kernel `DomainRedundancyKernel` aggiunto al progetto, che implementa il **pattern di Parallel Reduction** — uno dei fondamentali della programmazione CUDA e perfetto per corsi su architetture parallele.

---

## 🎯 Il Problema (Ridondanza rispetto al Dominio)

Una disequazione $D_i: \sum_k a_{ik} x_k \geq c_i$ è **ridondante rispetto al dominio** se il suo vincolo è già garantito dai bounds delle variabili $x_k \in [l_k, u_k]$.

### Condizione di Ridondanza

Per ogni vincolo, calcola il **minimo** che $\sum_k a_{ik} x_k$ può raggiungere nel dominio:

$$
M = \sum_{k=1}^{r} \min_{x_k \in [l_k, u_k]} (a_{ik} x_k) = \sum_{k=1}^{r} \begin{cases}
a_{ik} l_k & \text{se } a_{ik} > 0 \\
a_{ik} u_k & \text{se } a_{ik} < 0 \\
0 & \text{se } a_{ik} = 0
\end{cases}
$$

Se $M \geq c_i$, allora il vincolo è **ridondante**.

### Esempio Concreto

```
Vincolo:  2·x₁ + 3·x₂ ≥ 5
Dominio:  x₁ ∈ [2, 10], x₂ ∈ [1, 8]

Calcolo M:
  - Per x₁ (coeff=2>0):    min = 2 · 2 = 4
  - Per x₂ (coeff=3>0):    min = 3 · 1 = 3
  - Total M = 4 + 3 = 7

Verifica: 7 ≥ 5 ✓ → RIDONDANTE!
```

---

## ⚙️ Il Kernel: Parallel Reduction Tree

```cuda
__global__ void DomainRedundancyKernel(
    const float* A_transposed_dev,
    const float* C_dev,
    const float* L_dev,
    const float* U_dev,
    bool* IsRedundant_dev,
    int N, int R)
```

### Architettura di Calcolo

```
Grid:   [Blocco 0] [Blocco 1] [Blocco 2] ... [Blocco N-1]
        (Vincolo 0)(Vincolo 1)(Vincolo 2)    (Vincolo N-1)
           │           │          │               │
Block:  [T0 T1 ... T15]  ← BLOCK_DIM=16 thread per vincolo
```

**Ogni blocco** processa un vincolo indipendente.  
**I BLOCK_DIM thread** collaborano per sommare i contributi di tutte le R variabili.

---

## 🧮 Fasi di Calcolo

### **Fase 1: Accumulazione Parziale** (Coalesced Read)

```cuda
float local_sum = 0.0f;
#pragma unroll 4
for (int k = tx; k < R; k += BLOCK_DIM) {
    float a_ik = A_transposed_dev[k * N + i];
    
    float contribution;
    if (a_ik > 0.0f)
        contribution = a_ik * L_dev[k];
    else if (a_ik < 0.0f)
        contribution = a_ik * U_dev[k];
    else
        contribution = 0.0f;
    
    local_sum += contribution;
}
s_partial[tx] = local_sum;
__syncthreads();
```

**Cosa succede:**
- Ogni thread `tx` legge variabili `k = tx, tx+BLOCK_DIM, tx+2*BLOCK_DIM, ...`
- Gli accessi sono **coalescenti** (thread contigui leggono memoria contigua)
- `#pragma unroll 4` dice al compilatore di "srotolare" il loop per ridurre overhead
- Ogni thread accumula un **risultato parziale** in `s_partial[tx]`

**Memory Pattern:**
```
Thread 0: k=0, k=16, k=32, ...  (legge posizioni coalescenti)
Thread 1: k=1, k=17, k=33, ...
...
Thread 15: k=15, k=31, k=47, ...
```

---

### **Fase 2: Reduction Tree** (Log-Phase)

```cuda
#pragma unroll
for (int stride = BLOCK_DIM / 2; stride >= 1; stride /= 2) {
    if (tx < stride) {
        s_partial[tx] += s_partial[tx + stride];
    }
    __syncthreads();
}
```

**Il Pattern Fondamentale di Parallel Reduction:**

```
Iterazione 1 (stride=8):
  [T0]←→[T8]   [T1]←→[T9]   ... (8 coppie sommano)
  s_partial[0] += s_partial[8]
  s_partial[1] += s_partial[9]
  ...

Iterazione 2 (stride=4):
  [T0]←→[T4]   [T1]←→[T5]   ... (4 coppie sommano)
  s_partial[0] += s_partial[4]
  ...

Iterazione 3 (stride=2):
  [T0]←→[T2]   [T1]←→[T3]   ...
  s_partial[0] += s_partial[2]

Iterazione 4 (stride=1):
  [T0]←→[T1]
  s_partial[0] += s_partial[1]

Risultato finale in s_partial[0]!
```

**Complessità:** $O(\log \text{BLOCK_DIM})$ iterazioni.

**Visualizzazione della Convergenza:**
```
Passo 0: [a] [b] [c] [d] [e] [f] [g] [h]
Passo 1: [a+b]   [c+d]   [e+f]   [g+h]
Passo 2: [a+b+c+d]       [e+f+g+h]
Passo 3: [a+b+c+d+e+f+g+h]
```

---

### **Fase 3: Lettura Risultato Finale**

```cuda
if (tx == 0) {
    float min_value = s_partial[0];
    if (min_value >= C_dev[i]) {
        IsRedundant_dev[i] = true;
    }
}
```

Solo il thread 0 legge il risultato e decide se marcare il vincolo come ridondante.

---

## 🎓 Concetti CUDA Illustrati

| Concetto | Spiegazione | Dove Nel Codice |
|----------|------------|-------------------|
| **Coalesced Memory Access** | Thread contigui leggono memoria contigua → massima throughput | `A_transposed_dev[k * N + i]` dove `k = tx, tx+BLOCK_DIM, ...` |
| **Shared Memory** | Buffer veloce condiviso da tutti i thread del blocco | `__shared__ float s_partial[BLOCK_DIM]` |
| **Bank Conflicts** | Assenti perché accediamo s_partial[tx] in modo serializzato | Stride pattern: no conflict |
| **Synchronization** | `__syncthreads()` serializza il blocco tra le fasi | Dopo accumulo e dopo ogni iterazione reduction |
| **Warp Divergence** | Minimizzato: tutti i thread eseguono lo stesso codice | Condizione `if (tx < stride)` segue pattern di warp |
| **Loop Unrolling** | `#pragma unroll 4` dice al compilatore di duplicare il loop | Riduce overhead di salti e predizione rami |
| **Occupancy** | BLOCK_DIM=16 → 16 thread per blocco, basso overhead | Buon equilibrio tra parallelismo e semplicità |

---

## 📊 Complessità

| Aspetto | Valore |
|--------|--------|
| **Grid Size** | N blocchi (uno per vincolo) |
| **Block Size** | BLOCK_DIM thread |
| **Operazioni Aritmetiche** | O(R) per vincolo (linearmente scalabili) |
| **Iterazioni Reduction** | O(log BLOCK_DIM) |
| **Complessità Totale** | O(N·R) flop, O(log BLOCK_DIM) latenza di riduzione |

---

## 🔄 Pipeline Completo

Nel `main()` di `cuda_solver.cu`:

```c
// Fase 1: Transpose (coalescing pattern)
transposeCoalesced<<<dimGridTrans, dimBlockTrans>>>(...)

// Fase 2: Domain Redundancy (NUOVO - Parallel Reduction)
DomainRedundancyKernel<<<N, BLOCK_DIM>>>(...)

// Fase 3: Pairwise Inequality (2D kernel)
InequalityKernelShared<<<grid1, block1>>>(...)

// Fase 4: Copy results to host
cudaMemcpy(IsRedundant_host, IsRedundant_dev, ...)
```

**Implicazioni Pedagogiche:**
1. Fase 1 insegna **coalescing e memory layout**
2. Fase 2 insegna **parallel reduction** (il pattern, appunto)
3. Fase 3 insegna **2D block tiling** e **shared memory in tile**
4. Insieme: orchestrazione di kernel diversi

---

## ✅ Test di Validazione

### Test Case: `one_redundant.txt`

```
3 2
5 0 10       // D₀: 5·x₀ ≥ 10  →  x₀ ≥ 2
4 0 11       // D₁: 4·x₀ ≥ 11  →  x₀ ≥ 2.75
0 1 0        // D₂: 1·x₁ ≥ 0   →  x₁ ≥ 0
0 10
0 10
```

**Analisi Domain Redundancy:**
- D₀: min(5·0) = 0, c=10 → 0 ≱ 10 → NON ridondante (dominio non basta)
- D₁: min(4·0) = 0, c=11 → 0 ≱ 11 → NON ridondante
- D₂: min(0·0, 1·0) = 0, c=0 → 0 ≥ 0 → **RIDONDANTE** (garantito da dominio!)

**Output atteso:**
```
Domain Redundancy Results:
  [0]: NOT redundant (domain)
  [1]: NOT redundant (domain)
  [2]: REDUNDANT (domain)  ← NUOVO!

Pairwise Results:
  [0]: REDUNDANT (implicata da [1])
  [1]: NOT redundant
  [2]: NOT redundant

Total Redundant: 3 / 3
```

---

## 🚀 Estensioni Pedagogiche

### Estensione 1: Warp Shuffle
Dopo la reduction tree, usar `__shfl_down_sync()` per ridurre ulteriormente entro il warp (ancora più veloce per BLOCK_DIM ≤ 32):

```cuda
// Dopo le iterazioni normali
float val = s_partial[0];
#pragma unroll
for (int offset = warpSize/2; offset > 0; offset /= 2) {
    val += __shfl_down_sync(0xffffffff, val, offset);
}
```

### Estensione 2: Atomic Operations
Se multiple thread dovessero scrivere su uno stesso risultato (race-free):
```cuda
atomicOr((int*)&IsRedundant_dev[i], (int)true);
```

### Estensione 3: Multi-phase Kernels con Synchronization
Lanciare la reduction in fasi separate per studiare latency nascondi e occupancy.

---

## 📖 Riferimenti Teorici

1. **Harris et al. (2007)**: "Optimizing Parallel Reduction in CUDA" — paper classico
2. **NVIDIA CUDA Best Practices Guide**: Parallel Reduction section
3. **Corsi NVIDIA**: CUDA Training Series — Fundamental Patterns

---

## 💾 File Coinvolti

- [src/cuda_solver.cu](src/cuda_solver.cu): Implementazione del kernel (linee ~50-110)
- [src/utils.h](src/utils.h): Struttura dati
- [Makefile](Makefile): Build
- [README.md](README.md): Documentazione principale


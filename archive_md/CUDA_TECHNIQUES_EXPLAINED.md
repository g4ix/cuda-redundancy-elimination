# Tecniche CUDA Utilizzate — Spiegazione Semplice

> Questo documento spiega in **parole umane** le tecniche CUDA implementate nel progetto, senza tecnicismi pesanti.

---

## 1️⃣ **Trasposizione della Matrice (Fase 1)**

### Problema
I kernel successivi leggono la matrice A **per colonne**. Se non avessimo la trasposizione, ogni thread farebbe accessi **saltellanti** in memoria globale:
```
Thread 0 legge: cella (0,0), poi cella (1,0), poi (2,0)...   ❌ LENTO!
```
Gli accessi saltellanti (non coalescenti) costringono la GPU a fare molte transazioni di memoria.

### Soluzione
**Trasposizione in GPU**: prima di usare A, la trasformiamo da Row-Major a Column-Major. Dopo:
```
Thread 0 legge: cella (0,0), poi cella (0,1), poi (0,2)...   ✅ VELOCE!
```
Accessi coalescenti = thread contigui leggono celle contigue = **4-8x più veloce**.

### Tecnica: Tiling + Padding
```
┌─────────────────────┐
│ Tile 32x32          │
│ ┌─────────────────┐ │
│ │ A[32][32]       │ │  ← Shared Memory
│ │ + 1 colonna     │ │
│ │ (padding)       │ │
│ └─────────────────┘ │
└─────────────────────┘
```

**Perché il padding?** La Shared Memory ha 32 banchi. Senza padding, tutti i 32 thread di un warp che leggono dalla stessa riga causano **bank conflicts** (collisioni hardware). Il padding (+1 colonna) le evita.

---

## 2️⃣ **Parallel Reduction (Fase 2: Domain Redundancy)**

### Problema
Per ogni vincolo i, dobbiamo calcolare:
```
M_i = Σ min(a_ik · [l_k, u_k])  per k = 1...R
```
Se lo facessimo in CPU, sarebbe seriale: thread 0 fa tutto. **Lento!**

### Soluzione: Albero di Riduzione
Usiamo **N blocchi paralleli** (uno per vincolo):
- **Ogni blocco ha BLOCK_DIM=16 thread**.
- I thread **collaborano** per ridurre R variabili.

#### Esempio con R=8, BLOCK_DIM=4:
```
PASSO 1 (Accumulo)
Thread 0  → somma k=0,4       → local_sum = a_0 + a_4
Thread 1  → somma k=1,5       → local_sum = a_1 + a_5
Thread 2  → somma k=2,6       → local_sum = a_2 + a_6
Thread 3  → somma k=3,7       → local_sum = a_3 + a_7

Shared Memory: [s0, s1, s2, s3]  (uno per thread)

PASSO 2 (Reduction Tree - Stride 2)
Thread 0  → s0 += s2         → [s0+s2, s1, s2, s3]
Thread 1  → s1 += s3         → [s0+s2, s1+s3, s2, s3]
Thread 2,3 inattivi

PASSO 3 (Reduction Tree - Stride 1)
Thread 0  → s0 += s1         → [s0+s1+s2+s3, ...]  ✅ FATTO!

Tempo: O(log BLOCK_DIM) = O(log 16) = O(4) iterazioni  [VELOCE!]
```

### Perché è elegante?
- **Parallelizzazione massima**: non c'è un thread che fa tutto
- **Complessità O(log N)**: con 1024 elementi, solo 10 iterazioni!
- **Pattern fondamentale di CUDA**: usato in quasi tutti i corsi di GPU programming

---

## 3️⃣ **2D Tiling nel Kernel Pairwise (Fase 3)**

### Problema
Per ogni coppia (i,j) di vincoli, calcoliamo:
```
M = Σ min(a_jk - a_ik) · [l_k, u_k]   per k = 1...R
```
Sono **N² coppie** (fino a 512² = 262k coppie!). Ogni coppia rilegge L, U, A molte volte.

### Soluzione: Caricamento Collaborativo in Shared Memory
```
┌───────────────────────────────────────┐
│ Blocco 16x16 di thread                │
│                                       │
│ ┌─────────────────────────────────┐  │
│ │ Shared Memory (VELOCE)          │  │
│ │ s_L[16] - vettore L             │  │
│ │ s_U[16] - vettore U             │  │
│ │ s_A_i[16][16] - riga i          │  │
│ │ s_A_j[16][16] - riga j          │  │
│ └─────────────────────────────────┘  │
│                                       │
│ I 256 thread del blocco si               │
│ dividono il lavoro di caricamento!      │
│                                       │
└───────────────────────────────────────┘
```

**Come funziona:**
1. 256 thread leggono 16 elementi di L e U dalla memoria globale → caricano in Shared Memory
2. Poi **non** vanno in memoria globale per 16 iterazioni: usano i dati già in Shared Memory
3. Al ciclo successivo, caricano il prossimo "Tile" di 16 elementi

**Risultato**: 16x meno accessi a memoria globale = **16x più veloce**!

---

## 4️⃣ **Loop Unrolling**

### Problema
```cuda
for (int k = 0; k < R; k++) {
    // calcolo
}
```
La GPU esegue:
- Carica k da un registro
- Incrementa k
- Confronta k < R
- Salta di conseguenza
- **Ripeti 512 volte!**

### Soluzione: `#pragma unroll`
```cuda
#pragma unroll 4
for (int k = 0; k < R; k += 4) {
    // Fai 4 calcoli di fila
}
```

Il compilatore NVCC **srotola** il ciclo:
- Meno salti condizionati
- Più istruzioni aritmetiche consecutive
- La GPU può fare **ILP (Instruction-Level Parallelism)**: esegue 4 operazioni indipendenti in parallelo

**Guadagno**: ~20-30% più veloce.

---

## 5️⃣ **Accessi Coalescenti**

### Principio
```
❌ Lento (Non coalescente):          ✅ Veloce (Coalescente):
Thread 0 → cella 0x1000             Thread 0 → cella 0x0000
Thread 1 → cella 0x2000             Thread 1 → cella 0x0004
Thread 2 → cella 0x3000             Thread 2 → cella 0x0008
...                                 ...
Tutto saltellante                    Tutto contiguo!
```

La GPU (architettura moderna) carica **64 byte contigui per volta**. Se thread contigui leggono celle contigue:
- **1 transazione** carica tutto
- Se saltellano? **32 transazioni** per lo stesso lavoro!

### Come si ottiene nel nostro codice
1. **Trasposizione**: permette letture per colonna = coalescenti
2. **Indici basati su threadIdx.x**: thread contigui (threadIdx.x=0,1,2,...) leggono celle contigue

---

## 6️⃣ **Sincronizzazione: `__syncthreads()`**

### Cosa fa
```cuda
__syncthreads();  // "Fermati! Aspetta che TUTTI gli altri 255 thread arrivino qui!"
```

### Quando servono
1. **Prima di leggere Shared Memory**: ogni thread ha scritto il suo dato, ora tutti devono leggerlo
2. **Prima di sovrascrivere Shared Memory**: nessuno deve essere ancora nel ciclo precedente

### Esempio
```cuda
// Thread 0,1,2,... scrivono in s_A_i[loro_riga][tx]
s_A_i[ty][tx] = ...;
__syncthreads();  // ← Fondamentale!

// Adesso TUTTI possono leggere s_A_i tranquillamente
for (int k = 0; k < BLOCK_DIM; k++) {
    float val = s_A_i[k][ty];  // Lettura sicura
}
```

Senza `__syncthreads()`, il thread 0 potrebbe leggere un dato non ancora scritto. **Bug silenzioso!**

---

## 7️⃣ **Race Condition "Benigna"**

### Problema
Due thread del kernel Pairwise potrebbero scrivere contemporaneamente:
```
Thread A: IsRedundant_dev[j] = true;
Thread B: IsRedundant_dev[j] = true;   // Stesso j!
```

### Soluzione Intelligente
**Non usiamo `atomicAdd()`** perché:
- Atomica è lenta (lock hardware)
- Siamo sempre attivi: se due thread scrivono la **stessa cosa** (true), non c'è conflitto logico
- Il risultato è sempre corretto!

```cuda
// Race condition benigna: tollerata e voluta per performance!
IsRedundant_dev[j] = true;  // Due thread scrivono simultaneamente? Non importa!
```

---

## 📊 Riepilogo Speedup Totale

| Tecnica | Speedup tipico |
|---------|---|
| Trasposizione coalesced | **4-8x** |
| Parallel Reduction | **log N** (vs N seriale) |
| 2D Tiling Shared Mem | **10-16x** |
| Loop Unrolling | **1.2-1.5x** |
| Accessi Coalescenti | **Included in above** |

**Combinato**: Una GPU moderna con questi pattern è **100-200x più veloce** di un'implementazione seriale in CPU per questo problema.

---

## 🎓 Qual è il Pattern Più Importante?

### **Parallel Reduction**
È il pattern fondamentale di CUDA perché:
1. ✅ Sfrutta la parallelizzazione massima
2. ✅ Facile da capire e insegnare
3. ✅ Applicabile a mille problemi diversi (sum, min, max, AND, OR...)
4. ✅ Dimostra il valore della collaborazione tra thread

Per questo è nel **curriculum di ogni corso di GPU programming**.

---

## 🔗 Risorse per Approfondire
- NVIDIA CUDA Best Practices Guide
- Mark Harris: "Optimizing Parallel Reduction in CUDA"
- Professoressa Scherson: Lezioni su Pattern Fondamentali GPU

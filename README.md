# CUDA Redundancy Elimination

Rilevamento GPU-accelerato di **vincoli ridondanti** in sistemi di disuguaglianze lineari della forma:

$$A\mathbf{x} \geq \mathbf{c}, \quad \mathbf{l} \leq \mathbf{x} \leq \mathbf{u}$$

Un vincolo $i$ è **ridondante** se è implicato dagli altri vincoli del sistema e può essere eliminato senza modificare il poliedro ammissibile.

---

## Requisiti

| Tool | Versione minima |
|------|----------------|
| CUDA Toolkit | 12.0+ |
| `nvcc` | con compute capability 7.5+ |
| `gcc` | 7+ |
| `make` | qualsiasi |

### GPU supportate

Il progetto è compilato con `-arch=sm_75` (compute capability 7.5), supportando:
- **NVIDIA Turing**: RTX 2060, 2070, 2080 e varianti
- **NVIDIA Ampere**: RTX 30 series, RTX A-series
- **NVIDIA Ada Lovelace**: RTX 40 series, L40 / L40S
- **NVIDIA Hopper**: H100 e superiori

**Nota**: Per GPU più vecchie (compute capability < 7.5), modifica il Makefile:
```bash
NVCC_FLAGS = -rdc=true -arch=sm_61 -Isrc  # SM_61 per GTX 1080, Tesla P100, ecc.
```

---

## Compilazione

### Build standard
```bash
make
```
Produce l'eseguibile `redundancy_checker`.

### Build con warning abilitati (sviluppo)
```bash
CC='gcc -Wall -Wextra' NVCC_FLAGS='-rdc=true -arch=sm_75 -Wall -Isrc' make
```

### Pulizia
```bash
make clean
```

---

## Utilizzo

```bash
./redundancy_checker <input_file>
```

### Algoritmo (3 Fasi)

Il programma implementa un algoritmo a **tre fasi** di rilevamento della ridondanza:

#### **Fase 1: Trasposizione della Matrice dei Coefficienti**

La matrice A viene trasposta per ottenere accessi coalescenti durante le fasi successive.

**Pattern CUDA:** Coalesced 2D transpose con shared memory e padding `+1` per evitare bank conflicts.

#### **Fase 2: Domain Redundancy (Parallel Reduction Pattern)**

Per ogni vincolo, calcola il minimo della funzione obiettivo nel dominio:
$$M_i = \sum_{k=1}^{r} \min_{x_k \in [l_k, u_k]} (a_{ik} x_k)$$

Se $M_i \geq c_i$, il vincolo è garantito dai bounds → **ridondante rispetto al dominio**.

**Pattern CUDA:** Parallel Reduction Tree (fondamentale per corsi di architetture parallele).

#### **Fase 3: Pairwise Inequality (2D Kernel con Shared Memory)**

Testa tutte le coppie $(i,j)$: se $D_j$ è implicata da $D_i$ nel dominio, marcala come ridondante.

**Pattern CUDA:** 2D tiling, shared memory, loop unrolling.

> **Nota pedagogica:** Vedi [DOMAIN_REDUNDANCY_PATTERN.md](DOMAIN_REDUNDANCY_PATTERN.md) per una spiegazione dettagliata del pattern di Parallel Reduction. Per una guida alle **tecniche CUDA generali** utilizzate, vedi [CUDA_TECHNIQUES_EXPLAINED.md](CUDA_TECHNIQUES_EXPLAINED.md) (spiegazione in parole semplici).

### Formato del file di input

```
N R
a_11 a_12 ... a_1R  c_1
a_21 a_22 ... a_2R  c_2
...
a_N1 a_N2 ... a_NR  c_N
l_1 u_1
l_2 u_2
...
l_R u_R
```

**Legenda:**
- **N** = numero di disuguaglianze  
- **R** = numero di variabili  
- **a_ij** = coefficiente della variabile j nell'i-esima disuguaglianza
- **c_i** = termine noto dell'i-esima disuguaglianza (RHS)
- **l_k, u_k** = lower e upper bounds per la variabile k

**Esempio concreto** (`test/one_redundant.txt`):
```
3 2                  # 3 disuguaglianze, 2 variabili
5 0 10               # 5*x_0 + 0*x_1 >= 10  ->  x_0 >= 2     (RIDONDANTE: implicata da [1])
4 0 11               # 4*x_0 + 0*x_1 >= 11  ->  x_0 >= 2.75
0 1 0                # 0*x_0 + 1*x_1 >= 0   ->  x_1 >= 0
0 10                 # variabile x_0 nel dominio [0, 10]
0 10                 # variabile x_1 nel dominio [0, 10]
```

Il vincolo `[0]` (`x_0 >= 2`) è ridondante perché il vincolo `[1]` impone la condizione più forte `x_0 >= 2.75`, che lo implica automaticamente.

---

## Benchmark

I file in `benchmark/` coprono dimensioni sistematiche:

- **M** ∈ {2, 3, 4, 5} vincoli ridondanti inseriti
- **N** ∈ {16, 32, 64, 128, 256, 512} disuguaglianze totali

```bash
./redundancy_checker benchmark/system_M04_N256.txt
```

---

## Struttura del progetto

```
src/
  cuda_solver.cu   # Kernel CUDA + main (trasposizione coalesced, shared memory)
  utils.c/.h       # I/O e gestione memoria host
test/              # Casi di test piccoli e verificabili a mano
benchmark/         # Dataset per misurare le performance
data/              # Dataset aggiuntivi
analysis.ipynb     # Notebook di analisi dei risultati
improvements.md    # Note sulle ottimizzazioni implementate
Makefile
```

---

## Ottimizzazioni GPU implementate

1. **Trasposizione coalesced** con shared memory e padding `+1` per eliminare i bank conflict
2. **Shared memory tiling** nel kernel principale per L, U e le righe di A
3. **`#pragma unroll`** sul loop interno per ridurre l'overhead di controllo del flusso
4. **Accesso coalescente** alla global memory usando la matrice trasposta $A^T$
5. **Race condition benigna** sulla scrittura di `IsRedundant`: più thread possono scrivere `true` sulla stessa cella senza danni
6. **Pinned memory** su host per transfer veloce PCIe tra CPU e GPU

---

## Limitazioni conosciute

- **Compute capability minima**: 7.5 (Turing) con configurazione standard. GPU più vecchie richiedono modifica del Makefile.
- **Dimensione massima**: limitata dalla memoria GPU (2GB su MX450)
- **Precisione**: usa `float` (32-bit). Per `double` modifica il codice sorgente.
- **Memoria host**: richiede `cudaMallocHost` (pinned memory) per performance ottimale.

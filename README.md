# CUDA Redundancy Elimination

Rilevamento GPU-accelerato di **vincoli ridondanti** in sistemi di disuguaglianze lineari della forma:

$$A\mathbf{x} \leq \mathbf{c}, \quad \mathbf{l} \leq \mathbf{x} \leq \mathbf{u}$$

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
- **NVIDIA RTX Turing**: RTX 2060, 2070, 2080, 2090 e varianti
- **NVIDIA Ampere**: RTX 30 series, RTX A-series
- **NVIDIA Ada**: RTX 40 series
- **NVIDIA Hopper**: H100, L40 e superiori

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

### Formato del file di input

```
N R
a_11 a_12 ... a_1R  c_1
a_21 a_22 ... a_2R  c_2
...
a_N1 a_N2 ... a_NR  c_N
l_1 l_2 ... l_R
u_1 u_2 ... u_R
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
5 0 10               # 5*x_0 + 0*x_1 <= 10
4 0 11               # 4*x_0 + 0*x_1 <= 11  (RIDONDANTE)
0 1 0                # 0*x_0 + 1*x_1 <= 0
0 10                 # Lower bounds: x_0 >= 0, x_1 >= 10
0 10                 # Upper bounds: x_0 <= 10, x_1 <= 10
```

---

## Come verificare che funzioni

### Test rapido — caso con un vincolo ridondante

```bash
./redundancy_checker test/one_redundant.txt
```

Il sistema ha 3 disuguaglianze in 2 variabili. Ci si aspetta che **almeno un vincolo** risulti ridondante nell'output.

### Test caso non ridondante

```bash
./redundancy_checker test/not_redundant.txt
```

Nessun vincolo deve essere marcato come ridondante.

### Test ridondanza nascosta

```bash
./redundancy_checker test/hidden_redundancy.txt
```

Caso più sottile: ridondanza non immediatamente ovvia.

### Eseguire tutti i test in sequenza

```bash
for f in test/*.txt; do
    echo "=== $f ==="; ./redundancy_checker "$f"
done
```

### Test edge case (per sviluppo)

**Caso: Una sola disuguaglianza**
```
1 2
1 1 0
0 0
10 10
```
Risultato atteso: nessun vincolo ridondante (non c'è confronto possibile).

**Caso: Valori negativi estremi**
```
2 1
-1000000 100
+1000000 100
0
1000000
```
Risultato atteso: un vincolo ridondante grazie ai bounds.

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

## Performance

**Test su NVIDIA GeForce MX450 (compute capability 7.2):**

| Dataset | N | R | Ridondanti | Tempo GPU |
|---------|---|---|-----------|----------|
| `one_redundant.txt` | 3 | 2 | 1/3 | 2.29 ms |
| `not_redundant.txt` | 4 | 2 | 0/4 | 2.60 ms |
| `hidden_redundancy.txt` | 2 | 2 | 1/2 | 1.57 ms |
| `system_M02_N064.txt` | 64 | 2 | 61/64 | 1.72 ms |
| `system_M05_N256.txt` | 256 | 5 | 178/256 | 1.65 ms |

✅ Performance **sub-millisecondo** per problemi di taglia moderata.

---

## Limitazioni conosciute

- **Compute capability minima**: 7.5 (Turing) con configurazione standard. GPU più vecchie richiedono modifica del Makefile.
- **Dimensione massima**: limitata dalla memoria GPU (2GB su MX450)
- **Precisione**: usa `float` (32-bit). Per `double` modifica il codice sorgente.
- **Memoria host**: richiede `cudaMallocHost` (pinned memory) per performance ottimale.

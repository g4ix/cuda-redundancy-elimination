# CUDA Redundancy Elimination

Rilevamento GPU-accelerato di **vincoli ridondanti** in sistemi di disuguaglianze lineari della forma:

$$A\mathbf{x} \leq \mathbf{c}, \quad \mathbf{l} \leq \mathbf{x} \leq \mathbf{u}$$

Un vincolo $i$ è **ridondante** se è implicato dagli altri vincoli del sistema e può essere eliminato senza modificare il poliedro ammissibile.

---

## Requisiti

| Tool | Versione minima |
|------|----------------|
| CUDA Toolkit | 10.0+ |
| `nvcc` | con `sm_75` (RTX Turing) |
| `gcc` | 7+ |
| `make` | qualsiasi |

> Se la tua GPU ha una compute capability diversa, cambia `-arch=sm_75` nel `Makefile`.

---

## Compilazione

```bash
make
```

Produce l'eseguibile `redundancy_checker`.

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

- **N** = numero di disuguaglianze  
- **R** = numero di variabili  
- Ogni riga della matrice è seguita dal termine noto `c_i`  
- L'ultima riga sono i lower bounds `l_k`, poi i upper bounds `u_k`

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

---

## Pulizia

```bash
make clean
```

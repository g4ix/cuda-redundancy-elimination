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
Produce l'eseguibile `redundancy_checker` (kernel dominio con riduzione in shared memory).

### Build per l'ablation study (shared memory vs warp shuffle)
```bash
make both
```
Produce **due** eseguibili con l'unica differenza nella riduzione del kernel dominio:

- `redundancy_checker` — riduzione classica in **shared memory** (sequential addressing)
- `redundancy_checker_shfl` — riduzione con **warp shuffle** (`__shfl_down_sync`), compilato con `-DUSE_SHFL_REDUCTION`

Entrambe le versioni usano blocchi da 32 thread (un warp intero) per il kernel dominio, così l'unica variabile del confronto è la tecnica di riduzione. La versione attiva è indicata nell'output alla riga `Domain reduction: ...`. Il target `make shfl` costruisce solo la variante.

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

> **Nota pedagogica:** Note più approfondite su questi pattern (Parallel Reduction, tecniche CUDA generali, ecc.) sono raccolte in [_archive/archive_md/](_archive/archive_md/).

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
0 1 0                # 0*x_0 + 1*x_1 >= 0   ->  x_1 >= 0     (RIDONDANTE: garantita dal dominio)
0 10                 # variabile x_0 nel dominio [0, 10]
0 10                 # variabile x_1 nel dominio [0, 10]
```

Il vincolo `[0]` (`x_0 >= 2`) è ridondante perché il vincolo `[1]` impone la condizione più forte `x_0 >= 2.75`, che lo implica automaticamente. Anche il vincolo `[2]` (`x_1 >= 0`) è ridondante, ma per un altro motivo: è già garantito dal dominio `x_1 ∈ [0, 10]`, senza bisogno delle altre disuguaglianze. L'output riporta quindi `Redundant inequalities indices: 0, 2`.

---

## Benchmark

I dataset sono divisi in tre suite, ciascuna nella propria sottocartella di `benchmark/`:

- **`benchmark/benchmark_small/`**: **M** ∈ {2, 3, 4, 5} variabili, **N** ∈ {16, 32, 64, 128, 256, 512} disuguaglianze (regime overhead-bound, usato per il tempo end-to-end)
- **`benchmark/benchmark_large/`**: **M** ∈ {2, 3} variabili, **N** ∈ {1024, 2048, 4096, 8192, 16384} disuguaglianze (regime compute-bound, usato per il tempo dei soli kernel)
- **`benchmark/benchmark_vars/`**: **M** ∈ {2, 4, 8, 16, 17, 32, 33, 64} variabili, **N** = 4096 disuguaglianze (dipendenza dal numero di variabili, usata nell'ablation study)

```bash
./redundancy_checker benchmark/benchmark_small/system_M04_N256.txt
```

I file `system_*.txt` sono generati con [system_generator.py](system_generator.py) (vedi anche Sezione 5 della relazione per la lista completa delle opzioni):

```bash
python system_generator.py --vars 2,3,4,5 --inequalities 16,32,64,128,256,512 --seed 42
```

La raccolta dei tempi e la generazione dei grafici/tabelle di confronto avviene con [benchmark.py](benchmark.py):

```bash
# raccolta dati su questa macchina (suite piccola, default)
python benchmark.py --machine <nome_macchina>

# suite grande
python benchmark.py --machine <nome_macchina> \
    --benchmark-dir benchmark/benchmark_large --results-dir results/results_large

# grafici + tabella LaTeX a partire dai CSV raccolti
python benchmark.py --plots --results-dir results/results_small --plots-dir plots/plots_small --metric total
python benchmark.py --plots --results-dir results/results_large --plots-dir plots/plots_large --metric kernel
```

I CSV grezzi finiscono in `results/results_small/` e `results/results_large/`, i grafici PNG e la tabella LaTeX riassuntiva in `plots/plots_small/` e `plots/plots_large/`.

### Baseline CPU sequenziale

`make cpu` produce `redundancy_checker_cpu` (C puro, single-thread, nessuna dipendenza da CUDA): stesso algoritmo e stesso formato di output del binario CUDA, usato per quantificare lo speedup GPU vs seriale. Si misura con lo stesso script:

```bash
make cpu
python benchmark.py --machine ryzen3600_cpu --binary ./redundancy_checker_cpu \
    --benchmark-dir benchmark/benchmark_large --results-dir results/results_cpu
```

Copiando il CSV insieme a quelli delle GPU in `results/results_cpu_vs_gpu/` e rilanciando `--plots`, lo speedup viene calcolato automaticamente rispetto alla CPU (la macchina più lenta). La correttezza si verifica con `validate_tests.py --binary ./redundancy_checker_cpu`.

### Variante OpenMP (strong scaling su CPU)

`make omp` compila **lo stesso sorgente** `src/cpu_solver.c` con `-fopenmp`, producendo `redundancy_checker_omp`: le direttive `#pragma omp parallel for` sono attive solo quando il compilatore definisce `_OPENMP`, quindi le due versioni condividono esattamente il codice di calcolo e l'unica variabile del confronto è la parallelizzazione. Il risultato è deterministico e identico a quello sequenziale per qualsiasi numero di thread.

Il numero di thread si passa con `--threads` (imposta `OMP_NUM_THREADS` per il processo figlio, così il comando è identico su Windows e Linux):

```bash
make omp
python benchmark.py --machine ryzen3600_omp01 --binary ./redundancy_checker_omp --threads 1 \
    --benchmark-dir benchmark/benchmark_large --results-dir results/results_omp
# ... ripetere con --threads 2, 3, 6, 12 e le etichette omp02, omp03, omp06, omp12

python benchmark.py --plots --results-dir results/results_omp \
    --plots-dir plots/plots_omp --metric kernel
```

Lo speedup nei grafici viene calcolato rispetto alla configurazione più lenta (1 thread): è la curva di **strong scaling**.

### Ablation study: riduzione shared memory vs warp shuffle

Confronto delle due implementazioni della riduzione nel kernel dominio, **sulla stessa GPU** (non serve il confronto tra macchine). Ogni run stampa `Domain kernel time (ms)`, che `benchmark.py` salva nella colonna `Domain_ms`: è la metrica giusta per questo confronto, perché sul tempo totale la differenza è mascherata dal kernel a coppie (il vero collo di bottiglia).

```bash
make both

# due run sulla stessa scheda, con etichette diverse (es. gtx1660s)
python benchmark.py --machine gtx1660s_shared --binary ./redundancy_checker \
    --results-dir results/results_ablation
python benchmark.py --machine gtx1660s_shfl   --binary ./redundancy_checker_shfl \
    --results-dir results/results_ablation

# grafici/tabella sul tempo del SOLO kernel dominio
python benchmark.py --plots --results-dir results/results_ablation \
    --plots-dir plots/plots_ablation --metric domain
```

Con la suite piccola (R ∈ {2,3,4,5}) il tempo del kernel dominio è dominato dall'overhead di lancio e la differenza tra le due versioni risulta piccola: il valore dell'esperimento è mostrare la tecnica del warp shuffle e discutere *perché* qui incide poco (kernel non collo di bottiglia, R minimo). La correttezza va verificata a parte con `validate_tests.py --binary ./redundancy_checker_shfl`.

Per la dipendenza dal numero di variabili si usa la suite `benchmark_vars` (N = 4096, M fino a 64), sempre con etichette distinte per le due versioni:

```bash
python system_generator.py -o benchmark/benchmark_vars --vars 2,4,8,16,17,32,33,64 --inequalities 4096 --seed 42
python benchmark.py --machine rtx2060_shared --binary ./redundancy_checker \
    --benchmark-dir benchmark/benchmark_vars --results-dir results/results_vars
python benchmark.py --machine rtx2060_shfl   --binary ./redundancy_checker_shfl \
    --benchmark-dir benchmark/benchmark_vars --results-dir results/results_vars
```

Anche con M = 64 il kernel dominio resta tra 16 e 27 µs e il warp shuffle guadagna solo pochi microsecondi: la riduzione su un warp richiede sempre 5 passi, qualunque sia M (Sezione 6 della relazione).

### Confronto CPU/GPU sugli indici

`compare_cpu_gpu.py` esegue la baseline CPU e le versioni GPU sugli stessi file e confronta, file per file, gli indici delle disequazioni ridondanti (i CSV dei benchmark salvano solo il loro numero). Di default usa `benchmark_small` e `benchmark_large`; altre cartelle o file si passano come argomenti:

```bash
make both && make cpu
python compare_cpu_gpu.py --binary ./redundancy_checker --binary ./redundancy_checker_shfl
```

---

## Struttura del progetto

```
src/
  cuda_solver.cu     # Kernel CUDA + main (trasposizione coalesced, shared memory, i tre kernel)
  utils.c/.h         # I/O da file e gestione memoria host (pinned memory)
test/                # 6 casi piccoli con esito atteso noto
run_tests.sh/.bat    # Esegue il binario su tutti i test/ e lancia validate_tests.py
validate_tests.py    # Confronta l'output del binario con gli esiti attesi (PASS/FAIL)
system_generator.py  # Generatore di sistemi di disequazioni casuali per i benchmark
benchmark.py         # Raccolta tempi su una macchina + grafici/tabella di confronto tra macchine
compare_cpu_gpu.py   # Confronta gli indici ridondanti della baseline CPU con le versioni GPU
benchmark/           # Dataset di input per i benchmark
  benchmark_small/     # Suite piccola (N fino a 512)
  benchmark_large/     # Suite grande / stress test (N fino a 16384)
  benchmark_vars/      # N = 4096, M da 2 a 64 (dipendenza dal numero di variabili)
results/             # CSV grezzi prodotti da benchmark.py (uno per macchina) + tabelle riassuntive
  results_small/
  results_large/
plots/               # Grafici PNG prodotti da benchmark.py a partire dai CSV in results/
  plots_small/
  plots_large/
relazione/           # Relazione del progetto in LaTeX (sorgenti, immagini, PDF compilato)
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
7. **Warp shuffle** (`__shfl_down_sync`) come variante della riduzione nel kernel dominio, senza shared memory né `__syncthreads` (vedi *Ablation study*)

---

## Limitazioni conosciute

- **Compute capability minima**: 7.5 (Turing) con configurazione standard. GPU più vecchie richiedono modifica del Makefile.
- **Dimensione massima**: limitata dalla memoria GPU (2GB su MX450)
- **Precisione**: usa `float` (32-bit). Per `double` modifica il codice sorgente.
- **Memoria host**: richiede `cudaMallocHost` (pinned memory) per performance ottimale.

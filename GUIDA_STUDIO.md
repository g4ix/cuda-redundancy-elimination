# Guida allo studio — CUDA Redundancy Elimination

Guida per capire ogni parte del codice e della relazione, pensata per la preparazione all'orale. Ogni sezione spiega *cosa* fa il codice, *perché* è fatto così, e quale alternativa è stata scartata. In fondo, le domande d'esame probabili con le risposte.

---

## 1. Il problema in due minuti

Sistema di N disequazioni lineari `A·x ≥ c` con R variabili, ognuna limitata in un box `x_k ∈ [l_k, u_k]`. Un vincolo è **ridondante** se toglierlo non cambia l'insieme delle soluzioni.

### Il test fondamentale (tutto il progetto si regge su questo)

$D_i$ implica $D_j$ nel dominio se, per ogni $x$ nel box che soddisfa $D_i$, vale anche $D_j$. Il test usato è:

$$d_k = a_{jk} - a_{ik} \quad \text{(per ogni variabile } k\text{)}, \qquad \Delta = c_j - c_i$$

$$M = \sum_{k=1}^{R} \min_{x_k \in [l_k,\, u_k]} \big( d_k \, x_k \big)
\qquad\qquad
\boxed{\,M \ge \Delta \;\Rightarrow\; D_i \text{ implica } D_j \;\Rightarrow\; j \text{ ridondante}\,}$$

**Perché il minimo per componente?** Le variabili sono indipendenti su un box: il minimo di una somma di termini indipendenti è la somma dei minimi. Per ogni $k$:

$$\min_{x_k \in [l_k,\, u_k]} (d_k \, x_k) =
\begin{cases}
d_k \, l_k & \text{se } d_k > 0 \\
d_k \, u_k & \text{se } d_k < 0 \\
0          & \text{se } d_k = 0
\end{cases}$$

Questo è esattamente il ramo if/else che vedi in *tutti* i kernel.

**Dimostrazione che il test è corretto** (saperla = punti all'orale). Prendi $x$ nel box con $a_i \cdot x \ge c_i$. Allora:

$$a_j \cdot x \;=\; a_i \cdot x + (a_j - a_i)\cdot x \;\ge\; c_i + M \;\ge\; c_i + \Delta \;=\; c_j$$

Il primo $\ge$ usa l'ipotesi e la definizione di $M$ (che è il *minimo* di $(a_j-a_i)\cdot x$ sul box, quindi $\le$ del valore in $x$). Il secondo $\ge$ è la condizione del test. Quindi $x$ soddisfa $D_j$. $\square$

**Attenzione**: il test è *sufficiente ma non necessario*. Ignora il vincolo `a_i·x ≥ c_i` nel calcolo del minimo (minimizza su tutto il box, non solo sui punti che soddisfano D_i). Quindi: mai falsi positivi (soundness), possibili falsi negativi (incompletezza). Questo è il tema della Sezione 5 della relazione.

### Domain Redundancy (caso particolare, Fase 2)

Stesso test con un $a_i = 0$ fittizio: se

$$M_i = \sum_{k=1}^{R} \min_{x_k \in [l_k,\, u_k]} (a_{ik} \, x_k) \;\ge\; c_i$$

il vincolo è garantito dai soli bound del box, senza bisogno di altri vincoli. È un caso più semplice ($O(R)$ per vincolo invece di $O(N \cdot R)$) e per questo fa da screening preliminare.

### Vincoli mutuamente implicati (il tie-break)

Se D_i e D_j si implicano a vicenda (es. vincoli identici), il test scatta in entrambe le direzioni e — senza accorgimenti — verrebbero eliminati *entrambi*, cambiando il poliedro. Soluzione: il kernel calcola anche `M_rev` (implicazione inversa) e, in caso di mutua implicazione, marca solo quello con **indice maggiore**. Ne sopravvive sempre uno.

---

## 2. Architettura del progetto

```
input .txt ──> utils.c (lettura, pinned memory)
                 │  H2D copy
                 ▼
        [K1] transposeCoalesced        A → A^T (per accessi coalescenti in K3)
                 ▼
        [K2] DomainRedundancyKernel    1 blocco per vincolo, parallel reduction
                 ▼
        [K3] InequalityKernelShared    griglia 2D su tutte le coppie (i,j), tiling
                 │  D2H copy (array IsRedundant)
                 ▼
        printSummary (utils.c)
```

File principali:

| File | Ruolo |
|---|---|
| `src/cuda_solver.cu` | I 3 kernel + variante shuffle + `main` con la misurazione |
| `src/utils.c/.h` | I/O da file, pinned memory, stampe |
| `src/cpu_solver.c` | Riferimento su CPU: `make cpu` produce la versione sequenziale, `make omp` la stessa compilata con `-fopenmp` |
| `benchmark.py` | Raccolta tempi (mediana di 5 run) + grafici/tabelle |
| `system_generator.py` | Genera i dataset (riproducibili via `--seed`) |
| `validate_tests.py` | PASS/FAIL contro gli esiti attesi dei 6 casi in `test/` |
| `compare_cpu_gpu.py` | Confronta gli **indici** marcati da CPU e GPU, non i soli conteggi |

Le suite di input sono tre: `benchmark_small` (N fino a 512), `benchmark_large` (N fino a 16384, M = 2 e 3) e `benchmark_vars` (N fisso a 4096, M da 2 a 64, per studiare la dipendenza dal numero di variabili).

Parallelizzazione: la Fase 3 domina (O(N²·R)) ed è "embarassingly parallel", ogni coppia (i,j) è indipendente dalle altre, quindi un thread per coppia. La Fase 2 usa un blocco per disequazione con riduzione. Unica comunicazione tra thread: la scrittura su `IsRedundant` (race benigna).

---

## 3. utils.c — I/O e pinned memory

### `allocateHostMemory` — perché `cudaMallocHost` e non `malloc`?

```c
cudaMallocHost((void**)&data->A_host, N * R * sizeof(float));
```

`cudaMallocHost` alloca **pinned memory** (page-locked): pagine che il sistema operativo non può spostare né swappare. Conseguenze:

1. La GPU può leggerle via **DMA diretto**: con `malloc` normale, il driver deve prima copiare i dati in un buffer pinned interno (staging) e poi trasferirli → due copie invece di una.
2. Trasferimenti PCIe più veloci (tipicamente 1.5–2×).

Costo: la pinned memory è una risorsa scarsa (riduce la RAM paginabile), quindi si usa solo per i buffer effettivamente trasferiti. Qui i dati sono piccoli, nessun problema.

### `readInputFromFile`

Lettura sequenziale con `fscanf`: prima `N R`, poi N righe con R coefficienti + termine noto, poi R coppie `l u`. Ogni errore → cleanup (`fclose` + `freeHostMemory`) e `false`. `IsRedundant_host` viene azzerato subito (`memset`) per evitare falsi positivi da memoria sporca.

---

## 4. Kernel 1: `transposeCoalesced` — riga per riga

**Perché trasporre?** Nel kernel pairwise, i thread con `tx` consecutivi elaborano vincoli `i` consecutivi e devono leggere `A[i][k]` per lo stesso k. In row-major, `A[i][k]` e `A[i+1][k]` distano R elementi → 16 transazioni di memoria separate per warp. Nella trasposta, `A^T[k][i]` e `A^T[k][i+1]` sono adiacenti → **1 transazione coalescente**. Il costo O(N·R) della trasposizione si ripaga perché il pairwise fa O(N²) letture.

```c
#define TILE_DIM 32
#define BLOCK_ROWS 8
__shared__ float tile[TILE_DIM][TILE_DIM + 1];   // <-- il +1 è il punto chiave
```

- Blocco di 32×8 = 256 thread che processano una **tile 32×32**: ogni thread copre 4 righe (il loop `j += BLOCK_ROWS`). Perché non 32×32 = 1024 thread? Meno thread con più lavoro ciascuno = più instruction-level parallelism e meno overhead; è lo schema del sample NVIDIA di riferimento (Harris).

- **Il padding `+1`**: la shared memory è divisa in 32 banchi; l'indirizzo `word i` sta nel banco `i mod 32`. Con `tile[32][32]`, la *colonna* j della tile ha tutti gli elementi nello stesso banco (stride 32) → quando in scrittura i 32 thread di un warp leggono `tile[threadIdx.x][...]` (una colonna), 32 accessi allo stesso banco = **bank conflict a 32 vie** = serializzazione. Con `tile[32][33]` lo stride diventa 33, e `33 mod 32 = 1` → ogni elemento della colonna in un banco diverso → zero conflitti. Costo: 128 byte di shared in più. È la domanda d'orale più probabile in assoluto.

- **Fase di lettura**: `x = blockIdx.x*TILE + tx` scorre le *colonne* dell'originale, thread contigui leggono `idata[(y+j)*width + x]` con x contiguo → coalescente.

- **Fase di scrittura**: si *scambiano* gli indici di blocco (`x = blockIdx.y*TILE + tx`) e si legge la tile trasposta (`tile[threadIdx.x][threadIdx.y + j]`): così anche la scrittura su `odata` avviene per indirizzi contigui → coalescente. Senza la tile intermedia, o la lettura o la scrittura sarebbe per forza a stride.

- **`__syncthreads()` in mezzo**: barriera necessaria perché il thread che scrive `tile[a][b]` non è lo stesso che l'ha caricata; bisogna garantire che tutta la tile sia scritta prima che qualcuno la legga.

- **Guardie `if (x < width && ...)`**: gestiscono matrici non multiple di 32 (qui N e R arbitrari).

**Nota onesta (è anche nella relazione, §3.2):** la trasposta serve al *pairwise*. Il kernel dominio la legge con accessi *non* coalescenti (colonna i, stride N); per quel kernel sarebbe stata meglio la matrice originale. Non incide perché il dominio non è il collo di bottiglia.

---

## 5. Kernel 2: `DomainRedundancyKernel` — riga per riga

Struttura: **1 blocco = 1 vincolo** (`i = blockIdx.x`), 32 thread per blocco (`DOMAIN_BLOCK_DIM`), griglia di N blocchi.

### Fase 1 — accumulo parziale

```c
for (int k = tx; k < R; k += DOMAIN_BLOCK_DIM) {
    float a_ik = A_transposed_dev[k * N + i];
    ...
    local_sum += contribution;
}
```

Loop *strided*: il thread tx elabora le variabili tx, tx+32, tx+64… Se R ≤ 32 (i nostri casi), ogni thread fa al più un'iterazione e i thread con tx ≥ R restano a `local_sum = 0` (partecipano alla riduzione senza alterarla). Il ramo `a>0 / a<0 / a=0` seleziona il bound che minimizza il contributo (vedi §1).

### Fase 2 — riduzione ad albero (sequential addressing)

```c
s_partial[tx] = local_sum;
__syncthreads();
for (int stride = 16; stride >= 1; stride /= 2) {
    if (tx < stride) s_partial[tx] += s_partial[tx + stride];
    __syncthreads();
}
```

A ogni passo, i primi `stride` thread sommano l'elemento a distanza `stride`: 32 valori → 16 → 8 → 4 → 2 → 1, in log₂(32) = 5 passi. **Perché "sequential addressing"** (thread attivi compatti in testa, stride decrescente) invece dello schema interleaved (`tx % (2*stride) == 0`)? Due motivi da Harris: (1) niente bank conflict, perché i thread attivi accedono a indirizzi consecutivi; (2) niente divergenza *sparsa* dentro il warp — i thread attivi sono contigui, quindi gli inattivi si disattivano a interi gruppi.

### Fase 3 — solo il thread 0 scrive

```c
if (tx == 0 && s_partial[0] >= C_dev[i]) IsRedundant_dev[i] = true;
```

Un solo writer per vincolo → nessuna race qui.

**Perché 32 thread e non 16?** (a) 32 = un warp intero: con 16 si sprecava mezzo warp (l'hardware scheda sempre warp interi); (b) la variante shuffle *richiede* un warp pieno; (c) blocchi identici nelle due versioni = confronto equo nell'ablation.

---

## 6. Kernel 2-bis: `DomainRedundancyKernelShfl` — cosa cambia

Identica Fase 1. La riduzione diventa:

```c
for (int offset = 16; offset >= 1; offset >>= 1)
    local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
```

`__shfl_down_sync(mask, val, offset)`: ogni thread riceve il valore di `val` del thread a `lane + offset` **direttamente dal registro**, senza passare dalla memoria. Dopo 5 passi la lane 0 ha la somma totale.

Cosa sparisce rispetto alla versione shared:
- l'array `__shared__` (e le sue letture/scritture),
- tutte le `__syncthreads()` — dentro un warp l'esecuzione è già sincrona a livello hardware (lockstep, garantito dalla `_sync` con maschera).

### La maschera, in dettaglio

È un campo di **32 bit, uno per lane**: il bit k vale 1 se il thread in posizione k partecipa allo scambio. `0xffffffff` sono trentadue uni, cioè tutte le lane.

Serve perché **da Volta in poi i thread di un warp hanno program counter indipendenti** e non procedono più necessariamente in lockstep. Prima (fino a Pascal) le primitive si chiamavano `__shfl_down` senza suffisso e non dichiaravano nulla: se eri nel warp, c'eri. Le versioni `_sync` sincronizzano fra loro le lane nominate nella maschera prima di scambiare i registri, e pretendono che **tutte e sole** quelle lane eseguano l'istruzione: se ne nomini una che non arriva, il comportamento è indefinito.

Da qui il passaggio da 16 a 32 thread: con blocchi da 16, `0xffffffff` dichiarerebbe 32 lane partecipanti a fronte di 16 presenti. Le alternative sarebbero state `0x0000ffff` oppure `__activemask()`, entrambe più fragili e meno confrontabili.

Nel vostro kernel la condizione è rispettata: l'unico `return` anticipato dipende da `blockIdx.x`, quindi è uniforme su tutto il blocco (o escono tutti o nessuno); e i thread con tx ≥ R saltano il ciclo di accumulo ma **arrivano comunque** alla riduzione con `local_sum = 0`.

**Risultato dell'ablation (Sezione 6 della relazione):** sulla suite piccola nessuna differenza misurabile (regime overhead-bound, si riducono 2–5 valori). Sulla suite grande lo shuffle vince in 8 casi su 10 con mediana ~17%, ma il kernel dominio pesa lo 0,3% del totale, quindi irrilevante sul tempo complessivo. Sulla suite `vars`, fino a M = 64, lo shuffle vince in tutti e 8 i casi ma solo di 2–7 microsecondi, **e il vantaggio non cresce con M**: la riduzione su un warp richiede sempre 5 passi qualunque sia M, mentre con M cresce solo l'accumulo che la precede. L'ipotesi che servissero più variabili è quindi stata testata e smentita.

---

## 7. Kernel 3: `InequalityKernelShared` — il cuore (riga per riga)

**Mappatura**: griglia 2D, un thread per coppia:

```c
int i = blockIdx.x * BLOCK_DIM + tx;   // vincolo "che implica"
int j = blockIdx.y * BLOCK_DIM + ty;   // vincolo candidato all'eliminazione
bool valid = (i < N && j < N && i != j);
```

Blocchi 16×16 = 256 thread. Ogni blocco copre 16 valori di i × 16 valori di j. Osservazione chiave per il tiling: **tutti i thread del blocco usano le stesse 16 righe A_i e le stesse 16 righe A_j** → conviene caricarle una volta sola in shared memory invece che 256 volte dalla globale.

### Le shared e il perché di ogni scelta

```c
__shared__ float s_L[BLOCK_DIM], s_U[BLOCK_DIM];        // bound del dominio
__shared__ float s_A_i[BLOCK_DIM][BLOCK_DIM];           // tile dei vincoli i
__shared__ float s_A_j[BLOCK_DIM][BLOCK_DIM];           // tile dei vincoli j
```

Niente padding qui (a differenza della trasposizione): `s_A_i` viene letta lungo tx (riga contigua → banchi diversi, ok), `s_A_j` viene letta con indice `ty` uguale per tutti i thread di un warp → **broadcast hardware** (stesso indirizzo per tutto il warp = 1 sola transazione, non è un conflitto). Saperlo distinguere: conflitto = *indirizzi diversi nello stesso banco*; stesso identico indirizzo = broadcast, gratis.

### Il loop sui tile

Le R variabili vengono processate a blocchi di 16 (`numTiles = ceil(R/16)`):

```c
// caricamento (indici pensati per la coalescenza):
s_L[tx], s_U[tx]                          // solo la riga ty==0 li carica
s_A_i[ty][tx] = A^T[k_global][blockIdx.x*16 + tx]   // tx scorre i → contiguo → coalesced
s_A_j[ty][tx] = A^T[k_global][blockIdx.y*16 + tx]   // idem per j
__syncthreads();                          // tile completa prima di usarla
// calcolo:
for (k_local = 0; k_local < k_max; k_local++) {
    float d_k = s_A_j[k_local][ty] - s_A_i[k_local][tx];
    if (d_k > 0)      { M += d_k * s_L[k_local]; M_rev -= d_k * s_U[k_local]; }
    else if (d_k < 0) { M += d_k * s_U[k_local]; M_rev -= d_k * s_L[k_local]; }
}
__syncthreads();                          // prima di sovrascrivere la tile al giro dopo
```

Punti da saper spiegare:

- **Perché due `__syncthreads()` per iterazione?** La prima: nessuno legge la tile finché tutti hanno finito di scriverla. La seconda: nessuno *sovrascrive* la tile del giro successivo finché tutti hanno finito di leggerla (i thread non procedono alla stessa velocità).
- **`k_max = min(BLOCK_DIM, R - t*BLOCK_DIM)`**: l'ultimo tile può essere parziale se R non è multiplo di 16.
- **`#pragma unroll`**: srotola il loop interno (limite noto ≤ 16) → meno istruzioni di salto, più pipeline aritmetica (ILP).
- **`M_rev` calcolato in parallelo**: è $\min (a_i - a_j)\cdot x$, cioè il test nella direzione opposta, ottenuto "gratis" nello stesso loop notando che $\min(-d \cdot x) = -\max(d \cdot x)$ e il massimo usa il bound opposto del minimo.

### La scrittura finale e il tie-break

```c
if (valid && M >= Delta) {
    bool reverse_implies = (M_rev >= -Delta);
    if (!reverse_implies || j > i)
        IsRedundant_dev[j] = true;   // race benigna
}
```

- **Race benigna**: più thread (diversi i, stesso j) possono scrivere `true` sulla stessa cella. È innocuo perché tutti scrivono *lo stesso valore* e nessuno legge-modifica-scrive. Alternativa scartata: `atomicExch/atomicOr`, correttezza identica ma con costo di serializzazione. Diventerebbe *non* benigna se: scrivessimo valori diversi, o facessimo read-modify-write (es. un contatore → lì servirebbe `atomicAdd`).
- **Tie-break**: vedi §1. Se l'implicazione è mutua, elimina solo l'indice maggiore.

**Nota fine (per la lode):** perché eliminare "in blocco" è sicuro anche in catene di implicazioni? Il test $M$ è *superadditivo*:

$$M(i,k) \;\ge\; M(i,j) + M(j,k)$$

(il minimo di una somma è $\ge$ della somma dei minimi). Quindi l'implicazione *rilevata* è transitiva: ogni ciclo di implicazioni rilevate collassa in mutue implicazioni a coppie, che il tie-break risolve conservando sempre l'indice minimo della classe. Nessun gruppo può auto-eliminarsi.

---

## 8. `main()` — il ciclo di vita e la misurazione

Ordine delle operazioni e perché:

1. **`cudaFree(0)`** — trucco standard per forzare l'inizializzazione del contesto CUDA (centinaia di ms!) *fuori* dalla zona misurata.
2. **Allocazioni `cudaMalloc` + `cudaMemset(IsRedundant, 0)`** — l'azzeramento evita falsi positivi da memoria sporca del device.
3. **Copie H2D** dai buffer pinned.
4. **Warm-up**: un passaggio completo dei 3 kernel *non cronometrato*, poi re-azzeramento dei flag. Scalda le cache, porta la GPU alle frequenze di boost, paga eventuali lazy-initialization. Senza warm-up la prima misura è un outlier sistematico (il "cold start" descritto nella relazione).
5. **Misura con `cudaEvent`**: 
   - `startK → stopK` attorno ai 3 kernel = **tempo kernel** (la metrica per confrontare GPU);
   - `startDom → stopDom` attorno al solo kernel dominio = metrica dell'ablation;
   - `startAll → stopAll` include anche la copia D2H dei risultati = **tempo end-to-end**.

   **Perché eventi CUDA e non un timer CPU?** I lanci dei kernel sono *asincroni*: il controllo torna alla CPU subito. Un timer host misurerebbe il tempo di *accodamento*, non di esecuzione. Gli eventi vengono registrati nello stream del device e `cudaEventElapsedTime` dà il tempo GPU reale. `cudaEventSynchronize(stopAll)` blocca l'host finché tutto è finito.
6. **`cudaGetLastError()` dopo ogni lancio** — i lanci non ritornano errori direttamente (asincroni); così si intercettano configurazioni invalide.
7. **Cleanup**: `cudaFree`, `cudaEventDestroy`, `freeHostMemory`.

Configurazioni di lancio (saperle a memoria):

| Kernel | Blocco | Griglia |
|---|---|---|
| Trasposizione | 32×8 | ⌈R/32⌉ × ⌈N/32⌉ |
| Dominio | 32 | N (un blocco per vincolo) |
| Pairwise | 16×16 | ⌈N/16⌉ × ⌈N/16⌉ |

---

## 9. `cpu_solver.c` — i due riferimenti su CPU

Stesso algoritmo, C puro, `malloc` normale, niente trasposizione (in row-major l'accesso `A[i*R+k]` con k crescente è già sequenziale e cache-friendly). Cronometra con clock monotonico (`clock_gettime` / `QueryPerformanceCounter`) il solo calcolo, l'equivalente del "tempo kernel". Stesso formato di output, quindi funziona con `benchmark.py` e `validate_tests.py` senza modifiche.

**Un sorgente, due eseguibili.** `make cpu` compila la versione sequenziale, `make omp` la stessa con `-fopenmp`. Le due direttive `#pragma omp parallel for` sono racchiuse in blocchi `#ifdef _OPENMP`, quindi senza il flag il codice è identico a prima. Quella che conta è sul ciclo esterno della fase pairwise, dove sta il lavoro O(N²).

**Perché la race resta benigna anche qui.** Le coppie sono indipendenti, i dati letti sono condivisi e immutabili, e le uniche scritture sono `IsRedundant[j] = true`: stesso valore, nessuna rilettura. Quindi niente `critical`, niente `atomic`, e output identico al sequenziale per qualunque numero di thread.

**Perché il baseline è a un thread.** Lo speedup si definisce contro l'algoritmo *sequenziale*. A N=16384 la CPU impiega 3,5–4,3 s contro 11–41 ms delle GPU, cioè 105×–331×.

**Cosa aggiunge OpenMP.** Separa il contributo del parallelismo da quello dell'architettura GPU. Strong scaling misurato sul Ryzen 5 3600 (6 core fisici, 12 logici), N=16384, M=2:

| Thread | Tempo | Speedup | Efficienza |
|---|---|---|---|
| 1 | 3696 ms | 1,00× | 1,00 |
| 2 | 1885 ms | 1,96× | 0,98 |
| 3 | 1276 ms | 2,90× | 0,97 |
| 6 | 661 ms | 5,59× | 0,93 |
| 12 | 384 ms | 9,63× | 0,80 |

Due letture da saper dare. La rottura a 12 thread cade **esattamente** dove si superano i core fisici: è il simultaneous multithreading, due thread logici per core che condividono le stesse unità di esecuzione. E il controllo sequenziale puro (3520 ms) contro OpenMP a 1 thread (3696 ms) misura il 5% di overhead del runtime, motivo per cui lo speedup si calcola rispetto a quest'ultimo.

**Il confronto a tre**: 3520 ms sequenziale, 384 ms OpenMP a 12 thread, 10,9 ms su RTX 2060. La CPU recupera ~9×, la GPU aggiunge ~35× sopra la CPU satura.

---

## 10. Metodologia di benchmark — il perché di ogni scelta

| Scelta | Perché |
|---|---|
| Due suite (N≤512 e N≥1024) | Con N piccoli il tempo è dominato dai costi fissi (lancio kernel ~5–10 µs, driver, PCIe): regime **overhead-bound**, le GPU sono indistinguibili. Con N grandi domina il calcolo O(N²): regime **compute-bound**, emergono le vere gerarchie. |
| Tempo kernel come metrica principale | Esclude ciò che dipende da host/driver/bus e non dalla GPU. |
| Mediana di 5 ripetizioni | Robusta agli outlier (interferenze del SO, boost di frequenza); la media ne verrebbe trascinata. |
| Warm-up | Elimina il cold start (contesto, frequenze, cache). |
| Footprint di memoria analitico, non `cudaMemGetInfo` | Il dato runtime è dominato dai ~centinaia di MB del contesto CUDA e da ciò che altro usa la GPU → rumore. Il footprint calcolato è esatto e riproducibile. |
| Log-log nei grafici | Una legge di potenza N^α diventa una retta di pendenza α: la pendenza ~2 *dimostra visivamente* l'O(N²). |
| Verifica speedup vs rapporto FLOPS | RTX 2060 / GTX 1650 Max-Q ≈ 7,2/2,3 ≈ 3,1×, coerente con il ~3× misurato, quindi la metrica misura la GPU e non l'host. |
| Stress test con soli M = 2 e 3 | Il costo è O(N²·M): N determina il regime, M è un moltiplicatore. Due valori bastano a mostrare che le curve sono parallele. La dipendenza da M si studia a parte, a N fisso. |
| Suite `vars` con N fisso e M da 2 a 64 | Isola un fattore alla volta. I valori 16/17 e 32/33 stanno a cavallo delle soglie del codice: oltre 16 il pairwise usa più tile, oltre 32 scattano `k += 32` e la seconda tile della trasposizione. |
| Confronto sugli indici e non sui conteggi | Due implementazioni potrebbero marcarne lo stesso numero senza marcare le stesse: il conteggio è necessario ma non sufficiente. |

Istanze degeneri (quasi tutto ridondante nei dataset random): dichiarato in §4.5, irrilevante per i tempi perché il pairwise fa comunque *tutti* i confronti, qualunque sia l'esito. Il motivo è combinatorio: ogni disequazione ha N−1 possibili dominatori, e basta che uno la implichi. Infatti la frazione cresce con N (87,8% a N=1024, 99,9% a N=4096) e cala con M (da 3896 su 4096 a M=2 fino a 33 su 4096 a M=64).

### Cosa dimostra la verifica di correttezza, su tre livelli

1. **Sei casi con verità nota**, calcolata per enumerazione dei punti interi, uno per ramo dell'algoritmo: dominio, pairwise, assenza di ridondanza, implicazione visibile solo nel dominio, mutua implicazione col tie-break, lower bound non nulli.
2. **Conteggi coincidenti** fra quattro GPU, CPU sequenziale e cinque configurazioni OpenMP, su tutte le istanze dei benchmark.
3. **Indici coincidenti**, verificati con `compare_cpu_gpu.py` su tutte e tre le suite: 84 confronti, nessuna divergenza, comprese le configurazioni a più tile fino a M = 64.

---

## 11. Glossario CUDA minimo (le definizioni da saper dire)

- **Warp**: gruppo di 32 thread eseguiti in lockstep (SIMT). L'unità reale di scheduling: blocchi da 16 thread sprecano metà warp.
- **Divergenza**: thread dello stesso warp che prendono rami diversi di un `if` → l'hardware esegue entrambi i rami in serie mascherando i thread. Il ramo `a>0/a<0` nei kernel diverge, ma sono poche istruzioni (spesso risolte con predicazione, non veri salti): costo trascurabile.
- **Coalescenza**: quando i 32 thread di un warp accedono a indirizzi contigui e allineati, l'hardware fonde gli accessi in una/le minime transazioni da 32B–128B. Accessi a stride → transazioni sprecate.
- **Bank conflict**: la shared memory ha 32 banchi (word i → banco i mod 32). Thread dello stesso warp su *indirizzi diversi dello stesso banco* → serializzazione. Stesso indirizzo esatto → broadcast, gratis.
- **Occupancy**: rapporto warp attivi / warp massimi per SM. Serve a *nascondere la latenza*: mentre un warp aspetta la memoria (~400–800 cicli), lo scheduler esegue altri warp. Limitata da registri, shared memory per blocco e numero di thread.
- **Shared memory**: on-chip, ~100× più veloce della globale, visibile solo dentro il blocco, vive quanto il blocco. È la ragione del tiling.
- **`__syncthreads()`**: barriera per *tutti* i thread del blocco. Guai a metterla dentro un ramo divergente (deadlock). Non sincronizza tra blocchi (per quello serve terminare il kernel).
- **Pinned memory**: vedi §3.
- **Stream ed eventi**: code di esecuzione asincrone; gli eventi timestampano nel flusso del device (vedi §8). Tutto il progetto usa lo stream di default, quindi i tre kernel sono serializzati.
- **Maschera di attività**: campo di 32 bit che dichiara quali lane partecipano a una primitiva warp-level; serve da Volta, dove i thread hanno program counter indipendenti (vedi §6).
- **Strong scaling**: problema di dimensione fissa, si aumentano le unità di calcolo, si misura la riduzione del tempo. **Weak scaling**: si aumentano insieme problema e unità, si verifica se il tempo resta costante. Voi misurate il primo, su due assi: thread OpenMP e SM delle GPU.
- **Efficienza**: E = S/p, speedup diviso numero di unità. Nel confronto OpenMP p sono i thread; nel confronto fra GPU è il throughput aggregato SM × frequenza.
- **SMT (simultaneous multithreading)**: due thread logici per core fisico che condividono le stesse unità di esecuzione; il secondo sfrutta i cicli in cui il primo è in stallo. Non è nelle slide, sta nel capitolo 3 di Hennessy-Patterson, indicato come materiale di studio.

---

## 12. Domande probabili all'orale (con risposta breve)

1. **Perché il padding +1 nella tile della trasposizione?** → Rompe l'allineamento colonna/banco: stride 33 ≡ 1 (mod 32), la colonna finisce su 32 banchi diversi, zero conflitti. Senza: conflitto a 32 vie sulla lettura per colonna.
2. **Perché trasporre A se costa un kernel in più?** → Il pairwise legge A per colonne O(N²) volte; con A^T quelle letture diventano coalescenti. Costo O(N·R) una tantum contro beneficio su O(N²) accessi.
3. **La riduzione: perché sequential addressing?** → Thread attivi compatti: niente bank conflict, divergenza solo "a blocchi" e non sparsa dentro il warp (Harris).
4. **Cosa fa `__shfl_down_sync` e che vantaggi ha?** → Scambio diretto tra registri di lane dello stesso warp: elimina shared memory e barriere; sincronia garantita dentro il warp.
5. **Perché lo shuffle non migliora le prestazioni qui?** → La riduzione è su R ≤ 5 valori e il kernel dominio pesa ~0,3% del totale: il collo di bottiglia è il pairwise O(N²). L'ablation lo dimostra sperimentalmente.
6. **Perché la race condition è benigna? Quando servirebbe un atomic?** → Tutti scrivono lo stesso valore (`true`), nessun read-modify-write. Servirebbe atomic per un contatore (`atomicAdd`) o valori diversi.
7. **Perché due `__syncthreads()` nel loop dei tile?** → Una dopo il caricamento (leggere solo tile completa), una dopo il calcolo (non sovrascrivere tile ancora in uso).
8. **Perché eventi CUDA invece di un timer CPU?** → I lanci sono asincroni: il timer host misura l'accodamento, gli eventi misurano l'esecuzione reale sul device.
9. **Perché il warm-up e la mediana?** → Cold start (contesto, frequenze, cache) rende la prima run un outlier; la mediana è robusta agli outlier residui, la media no.
10. **Perché su istanze piccole le GPU sembrano uguali (e la MX450 "batte" la RTX 2060)?** → Regime overhead-bound: domina il costo fisso di lancio/driver/PCIe, che dipende dall'host, non dai CUDA core. Il confronto vero emerge solo compute-bound.
11. **Il metodo trova tutte le ridondanze?** → No: è sound ma incompleto. Non vede ridondanze da *combinazioni* di vincoli (servirebbe un LP per vincolo) né quelle che emergono solo sui punti interi (il test usa il rilassamento continuo — scelta conservativa che preserva la soundness).
12. **Come garantite di non eliminare due vincoli equivalenti insieme?** → Test inverso M_rev nello stesso loop; in caso di mutua implicazione si elimina solo l'indice maggiore. (Bonus: superadditività di M ⇒ l'implicazione rilevata è transitiva ⇒ nessun ciclo può auto-eliminarsi.)
13. **Perché blocchi da 32 thread nel kernel dominio?** → Un warp intero: niente mezzo warp sprecato, maschera shuffle valida, confronto equo tra le due riduzioni.
14. **Perché float e non double? Rischi?** → Dati interi piccoli: i prodotti sono esatti finché |valori| < 2²⁴. Su istanze con coefficienti grandi il confronto al bordo M ≈ Δ può sbagliare per arrotondamento → mitigazione: double o tolleranza esplicita (dichiarato nei limiti).
15. **Perché il baseline CPU è single-thread?** → Lo speedup si definisce vs l'algoritmo sequenziale; multicore risponderebbe a un'altra domanda e aggiungerebbe confondenti (scheduling, banda memoria).
16. **Come miglioreresti il progetto?** → Griglia triangolare (i<j, dimezza i confronti), skip dei vincoli già marcati, LP esatto per i casi dubbi, generatore con garanzia di feasibilità, double/tolleranza. (È la lista "sviluppi futuri" della Sezione 7.)
17. **Che complessità hanno le fasi?** → Trasposizione O(N·R); dominio O(N·R) lavoro totale, O(R/32 + log 32) passi paralleli per vincolo; pairwise O(N²·R) lavoro, O(R) per thread.
18. **Cos'è l'occupancy e da cosa è limitata qui?** → Warp attivi/massimi per SM; qui i kernel usano poca shared (≈2,2 KB il pairwise) e pochi registri → occupancy alta, non è il fattore limitante.
19. **A cosa serve la maschera `0xffffffff`?** → Dichiara quali lane partecipano allo scambio. Da Volta i thread di un warp hanno PC indipendenti, quindi la primitiva deve sapere chi si incontra in quel punto. Con 16 thread sarebbe scorretta: da qui il passaggio a 32.
20. **Perché l'efficienza OpenMP crolla a 12 thread?** → Perché si superano i 6 core fisici: da lì in poi sono thread logici che condividono le stesse unità di esecuzione (SMT). La rottura cade esattamente sulla soglia dichiarata nella tabella hardware.
21. **Come sapete che non è la banda di memoria a saturare?** → Si sarebbe degradata gradualmente già da 2–3 thread, mentre l'efficienza resta fra 0,98 e 0,93 fino a sei. E i dati stanno in cache (meno di mezzo MB), quindi il carico è compute-bound.
22. **Perché lo stress test usa solo M = 2 e 3?** → N determina il regime, M è un moltiplicatore: due valori bastano a mostrare curve parallele. La dipendenza da M è misurata a parte, a N fisso, nella suite `vars`.
23. **Il warp shuffle diventa utile con più variabili?** → No, l'abbiamo testato fino a M = 64: vince sempre ma di 2–7 µs, e il vantaggio non cresce. La riduzione su un warp fa sempre 5 passi, con M cresce solo l'accumulo che la precede.
24. **Perché L e U non sono in constant memory?** → Sarebbe legittimo, ma con R ≤ 5 occupano pochi byte, stanno in una riga di cache e nel pairwise sono già promossi in shared una volta per blocco: eliminerebbe una latenza già ammortizzata.
25. **Come garantite che GPU e CPU calcolino la stessa cosa?** → Su tre livelli: sei casi con verità nota per enumerazione, conteggi coincidenti su tutte le configurazioni, e confronto indice per indice su tutte le suite (84 confronti, nessuna divergenza).

---

*Consiglio per l'orale: per ogni scelta del progetto, la struttura della risposta è sempre "cosa fa, perché è meglio dell'alternativa, come lo abbiamo verificato". La relazione contiene già tutte e tre le parti; questa guida le collega al codice, e `DECISIONI.md` raccoglie le scelte una per una.*

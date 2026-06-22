# Modifiche applicate (review)

Riepilogo delle correzioni apportate al progetto in seguito alla review.

## 1. `src/cuda_solver.cu` — bug vincoli duplicati

**Problema:** se due vincoli si implicano a vicenda (es. identici: `d_k = 0`, `Delta = 0`), la
condizione `M >= Delta` valeva in entrambe le direzioni `(i,j)` e `(j,i)`, quindi venivano
marcati ridondanti **entrambi** ed eliminati tutti e due, alterando il poliedro.

**Fix:** nel kernel `InequalityKernelShared` ora si accumula anche `M_rev`, ovvero il minimo di
`(A_i - A_j)·x` (implicazione inversa). La scrittura finale diventa:

```c
if (valid && M >= Delta) {
    bool reverse_implies = (M_rev >= -Delta); // D_i implicata da D_j
    if (!reverse_implies || j > i) {
        IsRedundant_dev[j] = true;            // race condition benigna
    }
}
```

In caso di implicazione mutua si conserva sempre l'indice minore (si marca solo il maggiore).
Implicazioni a senso unico restano invariate.

**Verifica (simulazione della logica del kernel):**
- `one_redundant.txt` → ridondante `[0]`
- `not_redundant.txt` → `[]`
- `hidden_redundancy.txt` → `[0]`
- `is_redundant_n3r2.txt` → `[0]`
- `is_redundant_n8r4.txt` → `[0, 4, 7]`
- 3 vincoli identici → marca `[1, 2]` (ne conserva 1) ✔

## 2. `README.md` — convenzione, esempio, GPU

- Verso della disuguaglianza allineato al codice e alla relazione: da `A x <= c` a **`A x >= c`**
  (`printSystem`/`printSummary` stampano `>=`).
- Esempio `one_redundant.txt` riscritto in forma `>=`; il vincolo ridondante corretto è `[0]`
  (`x_0 >= 2`, implicato da `[1]` `x_0 >= 2.75`), non `[1]` come nella versione precedente.
- Corretti i nomi GPU: rimossa "RTX 2090" (inesistente); `L40/L40S` spostate sotto Ada Lovelace;
  Hopper lasciato con `H100`.

## 3. `Makefile` — target `profile`

**Problema:** il target passava `-f $$f -v $(BENCHMARK_VERB)` al binario, che però accetta un
solo argomento (`argc != 2`): il programma stampava USAGE e non eseguiva mai. `BENCHMARK_VERB`
inoltre non era definita.

**Fix:** ora si invoca `nsys profile --stats=true -o "profile_<nome>" ./redundancy_checker $$f`,
passando esclusivamente il file di input.

## 4. `relazione/cap2_formalizzazione.tex` — Capitolo 2 corretto

La formula e la condizione `M >= Delta` erano corrette, ma `M` era etichettato come **massimo**
mentre i valori usati (`d_k l_k` per `d_k > 0`) sono il **minimo** di `d_k x_k` sul dominio.
Nel file corretto l'operatore `max` diventa `min`, "massimo contributo" diventa "minimo
contributo (caso peggiore)" ed è aggiunta la derivazione che giustifica perché serva il minimo,
più un'osservazione sui vincoli mutuamente implicati (coerente con la fix al punto 1).

## Suggerimenti non applicati (opzionali)

- Separare con un secondo `cudaEvent` il tempo dei soli kernel da quello di alloc/transfer.
- Nella relazione (Sez. 5) dichiarare che il test è una condizione **sufficiente ma incompleta**
  (pairwise): non rileva ridondanze dovute a combinazioni di più vincoli.
- Completare Sez. 4.2 (hardware "DA CONTROLLARE"), 4.3 (grafici/tabella/profiling) e 5 (conclusioni).
- `#pragma unroll` su `k_max` (valore runtime): usare `unroll BLOCK_DIM` o correggere la dicitura.

# Modifiche applicate (review)

Riepilogo delle correzioni apportate al progetto in seguito alla review.

> **Aggiornamento (fase Domain Redundancy):** vedi l'ultima sezione di questo file
> per la revisione del nuovo kernel a due fasi e la verifica aggiornata.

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

---

# Aggiornamento — nuova fase "Domain Redundancy" (Parallel Reduction)

È stato aggiunto un secondo kernel, `DomainRedundancyKernel`, eseguito **prima** del test
pairwise. Per ogni vincolo $i$ calcola il minimo di $A_i \cdot x$ sul dominio $[l,u]$ tramite
un *parallel reduction tree* (un blocco per vincolo, `BLOCK_DIM` thread che riducono le $R$
variabili). Se $\min A_i\cdot x \ge c_i$, il vincolo è garantito dai soli bound → ridondante.

## Esito della revisione del nuovo kernel

**Correttezza: OK.** La logica (min componente per componente, riduzione ad albero con stride
dimezzato, scrittura del solo thread 0) è corretta. L'interazione con il test pairwise è *sound*:
un vincolo ridondante rispetto al dominio è implicato dal box, che è sempre presente, quindi
usarlo come implicante nel pairwise resta valido per transitività. Marcare tutti i vincoli
domain-redundant (anche duplicati) è sicuro perché il box non viene mai rimosso.

**Nota di performance (non un bug).** Nel ciclo di accumulo il kernel legge
`A_transposed_dev[k * N + i]`: thread consecutivi (`tx` → `k`) distano `N` in memoria, quindi
l'accesso **non è coalescente**, al contrario di quanto dice il commento `// memoria coalesced!`.
Per questo kernel la matrice *originale* row-major (`A[i*R + k]`) darebbe accessi contigui; la
trasposta conviene invece al kernel pairwise. Valutare se leggere la matrice originale qui
(va però mantenuta in memoria) oppure correggere il commento.

## Verifica aggiornata (logica a due fasi vs. verità a terra)

Confronto con la ridondanza vera (enumerazione dei punti interi del dominio):

| File | marcati | riduzione valida | sound (no falsi positivi) | completo sui casi feasibili |
|------|---------|------------------|---------------------------|------------------------------|
| `domain_redundant` | [1] | ✅ | ✅ | ✅ |
| `one_redundant` | [0, 2] | ✅ | ✅ | ✅ (prima trovava solo [0]) |
| `not_redundant` | [] | ✅ | ✅ | ✅ |
| `is_redundant_n3r2` | [0] | ✅ | ✅ | ✅ |
| `is_redundant_n8r4` | [0,4,7] | ✅ | ✅ | sistema infeasible (degenere) |
| `hidden_redundancy` | [0] | ✅ | ✅ | sistema infeasible (degenere) |
| `high_n` | 64/128 | ✅ | ✅ | sistema infeasible (degenere) |

La fase dominio ha aumentato la completezza: `one_redundant` ora trova anche il vincolo
`x_1 >= 0` (implicato dal lower bound), risultando completo. Il metodo resta *sound* ovunque e
la riduzione è sempre valida.

**Resta valido l'avviso sui dataset infeasibili** (`hidden_redundancy`, `is_redundant_n8r4`,
`high_n` hanno insieme ammissibile vuoto sui punti interi): su sistemi senza soluzioni la
ridondanza è banale e i conteggi non sono indicativi. Inserire un controllo di feasibilità nel
generatore.

## Allineamento documentazione

- `relazione/cap2_formalizzazione.tex` e `relazione/cap5_valutazioni.tex` sono già aggiornati con
  la fase dominio. La relazione "ufficiale" è ora in `chapters/`: assicurarsi che il contenuto di
  questi due file confluisca nei capitoli corrispondenti (manca un file dedicato alla Sezione 5
  "Valutazioni e limiti", promessa in `chapters/00_intro.tex`, prima di `06_conclusion.tex`).

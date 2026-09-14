# Registro delle decisioni

Ogni scelta del progetto con la sua motivazione, l'alternativa scartata e il dato che la
sostiene. Materiale di preparazione all'orale, non fa parte della consegna.

La struttura di ogni risposta è sempre la stessa: **cosa abbiamo fatto, perché, cosa
avremmo potuto fare invece, e come lo sappiamo.** Se una domanda ti coglie impreparato,
ripiega su quello schema.

---

## 1. Scelte algoritmiche

**Perché il test $M \ge \Delta$ e non una verifica esatta.**
Verificare se un vincolo è davvero ridondante significa risolvere un problema di
programmazione lineare per ciascuno: costoso e soprattutto sequenziale. Il test per
intervalli è invece una condizione sufficiente che si calcola in $O(r)$ con sole somme e
confronti, quindi è parallelizzabile in modo banale. Abbiamo scambiato completezza con
parallelizzabilità, ed è una scelta dichiarata in Sezione 5, non un limite nascosto.

**Perché il rilassamento continuo su un dominio intero.**
Il minimo viene calcolato su tutto il box continuo anche se le variabili sono intere.
È conservativo: se una disequazione è implicata sul continuo lo è a maggior ragione sui
punti interi, quindi la soundness è preservata. Calcolare il minimo sugli interi darebbe
un criterio più forte ma richiederebbe un problema di programmazione intera per coppia.

**Perché due fasi invece della sola pairwise.**
La fase di dominio cattura un tipo di ridondanza che il pairwise non vede: le disequazioni
garantite dai soli bound, senza il supporto di nessun'altra. Costa $O(N \cdot R)$ contro
$O(N^2 \cdot R)$, quindi è praticamente gratis, e migliora la completezza.
*Prova:* nel Test 6 la disequazione D1 viene marcata solo dalla fase di dominio, nessuna
coppia la implica.

**Perché il tie-break sull'indice maggiore.**
Con due disequazioni identiche il test scatta in entrambe le direzioni e, senza
accorgimenti, verrebbero eliminate entrambe, alterando il poliedro. Calcolando anche
l'implicazione inversa nello stesso ciclo si riconosce la mutua implicazione e se ne
conserva sempre una, quella di indice minore. *Prova:* Test 5, atteso `[1]` e non `[0,1]`.

**Perché $M_{\mathrm{rev}}$ costa quasi nulla.**
Il minimo di $(-d)\cdot x$ usa gli stessi $d_k$ già calcolati con i bound scambiati, quindi
si ottiene nello stesso ciclo senza letture aggiuntive: due accumulatori invece di uno.

---

## 2. Mappatura sulla GPU

**Perché un thread per coppia $(i,j)$ e non per riga.**
Il lavoro è $O(N^2)$ e le coppie sono indipendenti: è il parallelismo più fine disponibile
senza introdurre comunicazione. Un thread per riga darebbe solo $N$ thread, insufficienti a
saturare la GPU già a $N = 1024$.

**Perché blocchi $16 \times 16$ nel kernel pairwise.**
Sono 256 thread, multiplo di 32 quindi niente warp parziali, e sono abbastanza pochi da
lasciare più blocchi residenti per SM. La forma quadrata è quella che massimizza il riuso:
i 256 thread del blocco usano solo 16 righe $A_i$ e 16 righe $A_j$, quindi ogni riga
caricata in shared serve a 16 thread.

**Perché 32 thread nel kernel di dominio, quando prima erano 16.**
Tre ragioni, in ordine di importanza. Con 16 la maschera `0xffffffff` del warp shuffle
sarebbe scorretta, perché dichiarerebbe 32 lane partecipanti a fronte di 16 presenti.
Con 16 si spreca mezzo warp, dato che l'hardware scheda comunque warp interi. E avere la
stessa dimensione nelle due varianti rende il confronto dell'ablation equo, perché l'unica
variabile che cambia è la tecnica di riduzione.

**Perché un blocco per disequazione nella fase di dominio.**
Ogni disequazione richiede una riduzione indipendente sulle sue $R$ variabili: il blocco è
l'unità che può cooperare tramite shared memory o shuffle. Un thread per disequazione
avrebbe evitato la riduzione ma non avrebbe usato il pattern richiesto e non avrebbe
parallelizzato nulla lungo $R$.

**Perché la griglia completa e non triangolare.**
L'implicazione non è simmetrica: $D_i \Rightarrow D_j$ non dice nulla su $D_j \Rightarrow
D_i$, quindi servono entrambe le direzioni. Si potrebbe testare solo $i < j$ valutando
entrambi i versi nello stesso thread, dimezzando il lavoro: è la prima voce fra gli
sviluppi futuri, non è stata fatta per non complicare il kernel.

---

## 3. Memoria

**Perché trasporre $A$.**
Nel pairwise thread con `tx` consecutivi elaborano disequazioni consecutive e leggono lo
stesso coefficiente $k$ di righe diverse. In row-major quelle celle distano $R$ elementi,
quindi un warp genera fino a 16 transazioni separate; in $A^T$ sono adiacenti e si fondono
in una sola. Costa $O(N \cdot R)$ una volta, a fronte di $O(N^2)$ letture che ne
beneficiano.

**Perché la tile della trasposizione è $32 \times 33$ e non $32 \times 32$.**
La shared memory ha 32 banchi e la parola di indirizzo $i$ sta nel banco $i \bmod 32$. Con
stride 32 una colonna intera cade tutta nello stesso banco: 32 accessi serializzati. Con
stride 33, poiché $33 \bmod 32 = 1$, la colonna si distribuisce su 32 banchi distinti.
Costo: 128 byte in più per blocco.

**Perché nel kernel pairwise il padding non serve.**
`s_A_i[k][tx]` si legge lungo `tx`, quindi indirizzi consecutivi in banchi diversi.
`s_A_j[k][ty]` ha lo stesso indice per tutti i thread del warp, quindi è un broadcast
hardware, che non è un conflitto: il conflitto è fra indirizzi *diversi* nello stesso
banco, l'indirizzo identico viene servito una volta sola per tutti.

**Perché il tiling in shared memory nel pairwise.**
Senza, ogni riga verrebbe letta dalla globale una volta per thread che la usa, cioè 16
volte. Caricandola una volta in shared si paga una lettura e si serve tutto il blocco. È il
motivo per cui la latenza della globale non domina.

**Perché pinned memory sull'host.**
`cudaMallocHost` blocca le pagine in memoria, così la GPU può leggerle in DMA diretto.
Con `malloc` normale il driver deve prima copiarle in un buffer interno, quindi due copie
invece di una. Costo: la memoria pinned è una risorsa scarsa, ma qui i dati sono minuscoli.

**Perché `float` e non `double`.**
I dati di ingresso sono interi piccoli e i `float` rappresentano esattamente gli interi
fino a $2^{24}$: entro quel limite le somme sono esatte e non c'è nulla da guadagnare dalla
doppia precisione, che costerebbe il doppio in banda e sarebbe più lenta in calcolo sulle
schede consumer. Il limite è dichiarato in Sezione 5 con la mitigazione proposta.

**Perché $L$ e $U$ non sono in constant memory.**
Sarebbe una scelta legittima: sono di sola lettura e accessi uniformi. Con $R \le 5$ però
occupano una manciata di byte, stanno in una riga di cache e nel pairwise sono comunque
promossi in shared una volta per blocco, quindi la constant memory eliminerebbe una latenza
già ammortizzata. È la critica più fondata che ti possono muovere: rispondi così.

---

## 4. Sincronizzazione e correttezza

**Perché la race su `IsRedundant` è benigna.**
Più thread possono scrivere sulla stessa cella, ma scrivono tutti lo stesso valore
(`true`) e nessuno la rilegge durante il kernel. Non esiste quindi un ordine che produca un
risultato diverso. Diventerebbe un bug con valori diversi o con un ciclo
leggi-modifica-scrivi, per esempio un contatore, dove servirebbe `atomicAdd`.
*Prova:* GPU e CPU marcano gli stessi indici su tutte le suite.

**Perché due `__syncthreads()` per ogni tile.**
La prima garantisce che nessuno legga la tile prima che sia completa. La seconda che
nessuno la sovrascriva col tile successivo mentre altri thread la stanno ancora leggendo.
Toglierne una qualsiasi introduce una corsa reale, non benigna.

**Perché l'indirizzamento sequenziale nella riduzione.**
I thread attivi restano contigui in testa all'array: niente bank conflict, perché gli
indirizzi sono consecutivi, e divergenza pulita, perché i warp si disattivano interi invece
di alternare thread attivi e inattivi. È la terza versione delle slide sulla reduction, le
prime due hanno rispettivamente divergenza e conflitti.

**Perché il warp shuffle è solo una variante e non la versione principale.**
Perché l'ablation mostra che non serve: il kernel di dominio pesa lo 0,3% del tempo totale,
quindi ottimizzarlo non sposta nulla. Tenerlo come variante selezionabile a compile-time
permette di misurarlo senza duplicare il codice.

---

## 5. Metodologia di misura

**Perché gli eventi CUDA e non un timer sull'host.**
I lanci dei kernel sono asincroni: il controllo torna subito alla CPU, quindi un timer host
misurerebbe il tempo di accodamento, non di esecuzione. Gli eventi vengono registrati nello
stream del device e misurano il tempo reale sulla GPU.

**Perché il warm-up.**
La prima esecuzione paga l'inizializzazione del contesto, parte con la GPU a frequenze
ridotte e con le cache fredde. Senza warm-up la prima misura è un outlier sistematico,
ed è esattamente l'anomalia che avevamo osservato all'inizio.

**Perché la mediana e non la media.**
Un singolo picco anomalo, per esempio un'interferenza del sistema operativo, sposta la
media e lascia la mediana dov'è. Con cinque ripetizioni la mediana scarta per costruzione i
due valori estremi.

**Perché due suite di dimensioni diverse.**
Con $N$ piccolo il tempo è dominato dai costi fissi di lancio e trasferimento, che
dipendono da CPU, driver e bus: in quel regime le GPU sono indistinguibili e l'ordinamento
può risultare controintuitivo. Serviva una seconda suite abbastanza grande da entrare nel
regime compute-bound, dove il costo $O(N^2)$ domina.

**Perché metriche diverse per le due suite.**
Sulla suite grande usiamo il tempo dei soli kernel, perché è indipendente dall'host ed è
quello che misura la GPU. Sulla piccola usiamo l'end-to-end, perché il tempo dei kernel
sarebbe di pochi microsecondi, vicino alla risoluzione del cronometro e quindi inaffidabile.

**Perché il footprint analitico e non `cudaMemGetInfo`.**
La memoria letta a runtime è dominata dalle centinaia di MB riservati dal contesto CUDA,
indipendenti da $N$, ed è influenzata da qualunque altra applicazione usi la GPU, incluso
il desktop sui portatili. Il footprint calcolato è esatto, riproducibile e identico su
tutte le macchine.

**Perché lo stress test usa solo $M = 2$ e $3$.**
Il costo è $O(N^2 \cdot M)$: $N$ determina il regime, $M$ è un moltiplicatore. Due valori
bastano a verificare che le curve siano parallele, cioè che $M$ sposti la costante e non la
pendenza. La dipendenza da $M$ è studiata a parte, a $N$ fisso, nella suite `vars`.

**Perché la suite `vars` ha $N$ fisso e $M$ variabile.**
Per isolare un fattore alla volta. I valori 16, 17, 32, 33 sono scelti a cavallo delle
soglie del codice: oltre 16 il pairwise usa più tile, oltre 32 il kernel di dominio esegue
il passo `k += 32` e la trasposizione una seconda tile.

**Perché il baseline CPU è a un solo thread.**
Lo speedup si definisce rispetto all'algoritmo sequenziale. Un confronto con la versione
multicore risponderebbe a un'altra domanda e introdurrebbe variabili aggiuntive come
scheduling e banda di memoria. La versione multicore c'è comunque, ed è il terzo termine
di paragone.

**Perché OpenMP solo sulla CPU host di una macchina.**
Il confronto rilevante è seriale contro multicore contro GPU *sulla stessa CPU*, così
l'unica variabile è il paradigma. Misurarlo su quattro CPU diverse aggiungerebbe rumore
senza rispondere a nessuna domanda in più.

**Perché i thread scelti sono 1, 2, 3, 6 e 12.**
Sei e dodici sono i core fisici e i thread logici del Ryzen 5 3600, cioè le due soglie che
interessano; due e tre servono a verificare che sotto la soglia lo scaling sia lineare.
*Prova:* l'efficienza resta fra 0,98 e 0,93 fino a sei e crolla a 0,80 a dodici, cioè
esattamente dove si superano i core fisici.

---

## 6. Ingegneria del progetto

**Perché un sorgente unico con `#ifdef` invece di due file.**
Sia per l'ablation shared contro shuffle, sia per sequenziale contro OpenMP, le due varianti
condividono tutto tranne poche righe. Un sorgente unico garantisce che il resto del codice
sia identico bit per bit, quindi il confronto isola davvero la sola tecnica. Due file
divergerebbero alla prima modifica.

**Perché gli esperimenti sono in Python e non nel Makefile.**
`make` è uno strumento di build, ragiona per dipendenze e timestamp. Ripetere un binario
cinque volte, fare il parsing dello stdout, calcolarne la mediana e generare grafici è
logica applicativa, scomoda o impossibile in make. Nel Makefile resta la compilazione, dove
il modello a dipendenze serve davvero.

**Perché il seme fisso nel generatore.**
Rende i dataset rigenerabili byte per byte su qualunque macchina, quindi non serve
distribuirli per riprodurre gli esperimenti. Attenzione: la riproducibilità vale per il
comando completo, non per il singolo file, perché lo stato del generatore avanza.

**Perché confrontare gli indici e non solo i conteggi.**
Due implementazioni potrebbero marcarne lo stesso numero senza marcare le stesse: il
conteggio è una condizione necessaria ma non sufficiente. Il confronto indice per indice è
l'unica verifica che esclude questo caso.

**Perché sei casi di test e non uno grande.**
Ciascuno isola un ramo diverso dell'algoritmo: ridondanza da dominio, implicazione
pairwise, assenza di ridondanza, implicazione visibile solo nel dominio, mutua implicazione
col tie-break, e lower bound non nulli. Se un test fallisce, il nome dice già dove
guardare. Un caso grande direbbe solo che qualcosa non va.

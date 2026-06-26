# Quick Start Guide - Testing

## Compilazione (Prerequisito)

### Windows (Visual Studio Developer Command Prompt)
```cmd
cd cuda-redundancy-elimination
make clean
make
```

### Linux/macOS
```bash
cd cuda-redundancy-elimination
make clean
make
```

Se ricevi errori su compilatori CUDA/GCC, configura l'ambiente CUDA correctamente.

---

## Esecuzione dei Test

### Opzione 1: Script Automatico

**Windows**:
```cmd
run_tests.bat
```

**Linux/macOS**:
```bash
chmod +x run_tests.sh
./run_tests.sh
```

Lo script eseguirà tutti i 4 test case e mostrerà i risultati.

### Opzione 2: Test Singoli

```bash
./redundancy_checker test/one_redundant.txt
./redundancy_checker test/not_redundant.txt
./redundancy_checker test/hidden_redundancy.txt
./redundancy_checker test/domain_redundant.txt    # NUOVO
```

### Opzione 3: Validazione Automatica

```bash
python3 validate_tests.py
# oppure
python validate_tests.py
```

Lo script Python verifica automaticamente che gli output corrispondano ai valori attesi.

---

## Output Atteso

### Test 1: `domain_redundant.txt` (NUOVO)
```
INPUT DATA:
  N=2, R=2
  [0]: 2·x₀ + 3·x₁ ≥ 5
  [1]: -x₀ - x₁ ≥ -100

Domain Redundancy Results:
  [0]: NOT redundant (domain)
  [1]: REDUNDANT (domain)     ← Garantito dai bounds!

Pairwise Inequality Results:
  [0]: REDUNDANT (implicata da [1])
  [1]: NOT redundant (pairwise)

Total redundant inequalities: 2 / 2
GPU memory usage: XXXX B
Total elapsed time (GPU computation): X.XX ms
```

**Spiegazione**:
- D₁ è ridondante dal dominio perché $-x_0 - x_1 \geq -100$ è già garantito da $[0,10]^2$
- D₀ è ridondante dal test pairwise perché D₁ la implica logicamente

### Test 2: `one_redundant.txt`
```
Total redundant inequalities: 2 / 3
[0]: REDUNDANT (pairwise)
[2]: REDUNDANT (domain)       ← x₁ ≥ 0 è garantito dal dominio!
```

**Novità**: Prima il test domain non era eseguito, quindi solo D₀ era marcato ridondante.  
**Adesso**: D₂ è anche marcato (corretto!).

### Test 3: `not_redundant.txt`
```
Total redundant inequalities: 0 / 2
```

### Test 4: `hidden_redundancy.txt`
```
Total redundant inequalities: 3 / 3
[0], [1], [2]: REDUNDANT (domain)    ← Tutti garantiti dai bounds
```

---

## Interpretazione dei Risultati

### ✅ TEST PASSATO
Se il script Python stampa:
```
✅ TEST PASSATO!
✅ PASS  Test 1: Domain Redundant
✅ PASS  Test 2: One Redundant (Pairwise)
✅ PASS  Test 3: Not Redundant
✅ PASS  Test 4: Hidden Redundancy

Punteggio: 4/4
🎉 TUTTI I TEST PASSATI!
```

### ❌ TEST FALLITO
Se qualche test fallisce:
```
❌ FAIL  Test 1: Domain Redundant
  Expected redundant indices: [0, 1]
  Observed redundant indices: [1]
```

Controlla:
1. Il codice è stato compilato correttamente
2. L'eseguibile è nel PATH
3. I test file non sono stati modificati

---

## Dettagli Tecnici

### File di Test

| File | Scopo | Vincoli | Domain Red. | Pairwise Red. | Total |
|------|-------|---------|-------------|---------------|-------|
| `domain_redundant.txt` | Domain redundancy demo | 2 | 1 | 1 | 2 |
| `one_redundant.txt` | Pairwise redundancy | 3 | 1 | 1 | 2 |
| `not_redundant.txt` | No redundancy | 2 | 0 | 0 | 0 |
| `hidden_redundancy.txt` | All domain redundant | 3 | 3 | 0 | 3 |

### Fasi di Esecuzione

1. **Host**: Lettura input file (CPU)
2. **GPU Fase 1**: Trasposizione matrice (coalesced)
3. **GPU Fase 2**: **Domain Redundancy** (Parallel Reduction) ← NUOVO
4. **GPU Fase 3**: Pairwise Inequality (2D tiling)
5. **Host**: Scrittura risultati (CPU)

Ogni fase è **temporizzata** separatamente.

---

## Profiling (Opzionale)

### Con NVIDIA Nsys
```bash
make profile
```

Genera file `.nsys-rep` per ogni benchmark. Usa NVIDIA Nsys GUI per analizzare:
- Occupancy di ciascun kernel
- Memory throughput
- Warp efficiency

### Con NVIDIA Compute Profiler
```bash
ncu redundancy_checker test/one_redundant.txt
```

---

## Troubleshooting

### Errore: "Impossibile trovare il file specificato"
```bash
# Assicurati di avere CUDA Toolkit installato
nvcc --version

# Se non trovato, installa CUDA da: https://developer.nvidia.com/cuda-downloads
```

### Errore: "CUDA Error: invalid device ordinal"
```bash
# Verifica di avere una GPU NVIDIA compatibile
nvidia-smi

# Se non riconosciuta, aggiorna i driver: https://www.nvidia.com/Download/driverDetails.aspx
```

### Test produce output vuoto
```bash
# Verifica che i test file non siano corrotti
cat test/one_redundant.txt

# Se il file sembra OK, ricompila
make clean && make
```

### Python validation script non funziona
```bash
# Installa Python 3
python3 --version

# Se non disponibile, scarica da: https://www.python.org/downloads/
# Nota: Non è richiesto per eseguire i test, solo per validazione automatica
```

---

## Risultati Attesi per il Corso

Questo test suite dimostra:

✅ **Parallel Reduction Pattern** (Domain Redundancy kernel)
- Accumulazione parallela
- Reduction tree con stride logaritmico
- Shared memory sincronizzata

✅ **Memory Hierarchy** 
- Global Memory (coalesced read)
- Shared Memory (reduction)
- Register (local_sum)

✅ **Synchronization**
- `__syncthreads()` tra fasi
- Warp-level coherence

✅ **Correctness**
- No false positives
- Completo su ridondanza dominio
- Preciso su implicazioni pairwise

---

## Documenti Correlati

- [TEST_VALIDATION_GUIDE.md](TEST_VALIDATION_GUIDE.md): Dettagli matematici dei test
- [DOMAIN_REDUNDANCY_PATTERN.md](DOMAIN_REDUNDANCY_PATTERN.md): Spiegazione del pattern CUDA
- [README.md](README.md): Documentazione principale
- [relazione/cap5_valutazioni.tex](relazione/cap5_valutazioni.tex): Analisi delle limitazioni


# Test Cases per Domain Redundancy Kernel

## Panoramica

Questo documento descrive i test case per validare il nuovo kernel `DomainRedundancyKernel` e la pipeline a 2 fasi.

### Configurazione di Test

**Dominio per tutti i test**: $x_0 \in [0, 10]$, $x_1 \in [0, 10]$

---

## Test 1: `test/domain_redundant.txt` (NUOVO)

**Descrizione**: Vincolo completamente ridondante rispetto al dominio.

### Dati Input
```
N=2, R=2
D₀: 2·x₀ + 3·x₁ ≥ 5
D₁: -1·x₀ - 1·x₁ ≥ -100
x₀ ∈ [0, 10], x₁ ∈ [0, 10]
```

### Calcolo Domain Redundancy

**Vincolo D₀** (`2·x₀ + 3·x₁ ≥ 5`):
```
M₀ = min(2·x₀) + min(3·x₁)
   = (coeff=2>0, min_x₀=0) + (coeff=3>0, min_x₁=0)
   = 2·0 + 3·0 = 0
c₀ = 5
Condizione: M₀ ≥ c₀  →  0 ≥ 5  →  FALSE
→ D₀ è NOT redundant (dominio non basta)
```

**Vincolo D₁** (`-1·x₀ - 1·x₁ ≥ -100`):
```
M₁ = min(-1·x₀) + min(-1·x₁)
   = (coeff=-1<0, min_x₀=-1·10=-10) + (coeff=-1<0, min_x₁=-1·10=-10)
   = -10 + (-10) = -20
c₁ = -100
Condizione: M₁ ≥ c₁  →  -20 ≥ -100  →  TRUE
→ D₁ è REDUNDANT (garantito dal dominio!)
```

### Output Atteso (Domain Phase)
```
[0]: NOT redundant (domain)
[1]: REDUNDANT (domain) ✓
```

### Pairwise Phase
```
D₀: 2·x₀ + 3·x₁ ≥ 5   vs   D₁: -x₀ - x₁ ≥ -100
Differenza: d = [2-(-1), 3-(-1)] = [3, 4]
Delta = -100 - 5 = -105

Min di (d·x):
  - coeff(x₀)=3>0: contributo = 3·0 = 0
  - coeff(x₁)=4>0: contributo = 4·0 = 0
  M = 0

Condizione: M ≥ Delta  →  0 ≥ -105  →  TRUE
→ D₁ implica D₀!
```

### Output Finale Atteso
```
Total Redundant: 2 / 2
[0]: REDUNDANT (implicata da D₁ pairwise)
[1]: REDUNDANT (dominio)
```

---

## Test 2: `test/one_redundant.txt` (ESISTENTE)

**Descrizione**: Un vincolo ridondante pairwise (già presente).

### Dati
```
N=3, R=2
D₀: 5·x₀ ≥ 10     →  x₀ ≥ 2
D₁: 4·x₀ ≥ 11     →  x₀ ≥ 2.75
D₂: 1·x₁ ≥ 0      →  x₁ ≥ 0
x₀ ∈ [0, 10], x₁ ∈ [0, 10]
```

### Domain Redundancy Analysis

**D₀** (`5·x₀ ≥ 10`):
```
M₀ = 5·0 = 0
c₀ = 10
0 ≥ 10  →  FALSE  →  NOT redundant (dominio)
```

**D₁** (`4·x₀ ≥ 11`):
```
M₁ = 4·0 = 0
c₁ = 11
0 ≥ 11  →  FALSE  →  NOT redundant (dominio)
```

**D₂** (`1·x₁ ≥ 0`):
```
M₂ = 1·0 = 0
c₂ = 0
0 ≥ 0  →  TRUE  →  REDUNDANT (dominio) ✓
```

### Output Atteso (Combined)
```
Total Redundant: 2 / 3
[0]: REDUNDANT (implicata da D₁ pairwise)
[1]: NOT redundant
[2]: REDUNDANT (dominio)
```

---

## Test 3: `test/not_redundant.txt` (ESISTENTE)

**Descrizione**: Nessun vincolo ridondante.

### Dati
```
N=2, R=2
D₀: 1·x₀ ≥ 2
D₁: 1·x₁ ≥ 3
x₀ ∈ [0, 10], x₁ ∈ [0, 10]
```

### Domain Redundancy
```
M₀ = 1·0 = 0,  c₀=2  →  0 ≥ 2  →  FALSE
M₁ = 1·0 = 0,  c₁=3  →  0 ≥ 3  →  FALSE
```

### Pairwise
Nessun vincolo implica l'altro (coefficienti non confrontabili).

### Output Atteso
```
Total Redundant: 0 / 2
[0]: NOT redundant
[1]: NOT redundant
```

---

## Test 4: `test/hidden_redundancy.txt` (ESISTENTE)

**Descrizione**: Ridondanza nascosta nel dominio (aggiunto).

### Dati
```
N=3, R=2
D₀: 0·x₀ + 0·x₁ ≥ -50
D₁: 1·x₀ ≥ -5
D₂: 1·x₁ ≥ 0
x₀ ∈ [0, 10], x₁ ∈ [0, 10]
```

### Domain Redundancy
```
D₀: M₀ = 0 ≥ -50  →  TRUE  →  REDUNDANT (dominio) ✓
D₁: M₁ = -5 ≥ -5  →  TRUE  →  REDUNDANT (dominio) ✓
D₂: M₂ = 0 ≥ 0   →  TRUE  →  REDUNDANT (dominio) ✓
```

### Output Atteso
```
Total Redundant: 3 / 3
[0]: REDUNDANT (dominio)
[1]: REDUNDANT (dominio)
[2]: REDUNDANT (dominio)
```

---

## Script di Validazione (Bash/PowerShell)

### Su Linux/macOS
```bash
#!/bin/bash

BINARY="./redundancy_checker"
TEST_DIR="test"

# Test 1
echo "=== Test 1: domain_redundant.txt ==="
$BINARY $TEST_DIR/domain_redundant.txt | tee test1_output.txt
echo ""

# Test 2
echo "=== Test 2: one_redundant.txt ==="
$BINARY $TEST_DIR/one_redundant.txt | tee test2_output.txt
echo ""

# Test 3
echo "=== Test 3: not_redundant.txt ==="
$BINARY $TEST_DIR/not_redundant.txt | tee test3_output.txt
echo ""

# Test 4
echo "=== Test 4: hidden_redundancy.txt ==="
$BINARY $TEST_DIR/hidden_redundancy.txt | tee test4_output.txt
```

### Su Windows (PowerShell)
```powershell
$binary = ".\redundancy_checker.exe"
$testDir = "test"

Write-Host "=== Test 1: domain_redundant.txt ===" -ForegroundColor Cyan
& $binary "$testDir\domain_redundant.txt" | Tee-Object -FilePath "test1_output.txt"

Write-Host "`n=== Test 2: one_redundant.txt ===" -ForegroundColor Cyan
& $binary "$testDir\one_redundant.txt" | Tee-Object -FilePath "test2_output.txt"

Write-Host "`n=== Test 3: not_redundant.txt ===" -ForegroundColor Cyan
& $binary "$testDir\not_redundant.txt" | Tee-Object -FilePath "test3_output.txt"

Write-Host "`n=== Test 4: hidden_redundancy.txt ===" -ForegroundColor Cyan
& $binary "$testDir\hidden_redundancy.txt" | Tee-Object -FilePath "test4_output.txt"
```

---

## Metriche di Validazione

| Test | Vincoli | Domain Redundant | Pairwise Redundant | Total |
|------|---------|------------------|--------------------|-------|
| Test 1 | 2 | 1 (D₁) | 1 (D₀) | 2/2 ✓ |
| Test 2 | 3 | 1 (D₂) | 1 (D₀) | 2/3 ✓ |
| Test 3 | 2 | 0 | 0 | 0/2 ✓ |
| Test 4 | 3 | 3 (all) | 0 | 3/3 ✓ |

---

## Pattern Attendibili

### Pattern 1: Domain Catches Trivial Redundancy
Se $\min(a_i \cdot x) \geq c_i$, il vincolo è immediatamente marcato in Domain phase.

### Pattern 2: Pairwise Catches Logical Implications
Vincoli non catturati da Domain (es. `5x ≥ 10` vs `4x ≥ 11`) sono rilevati da Pairwise.

### Pattern 3: No False Positives
Nessun vincolo viene marcato come ridondante se non lo è veramente.

### Pattern 4: Warp Efficiency
Con BLOCK_DIM=16, per R=2 variabili:
- Fase 1: thread 0,1 leggono, thread 2-15 idle (warp divergence minimo)
- Fase 2: reduction in 4 iterazioni (log₂16)

---

## Comandi di Test (Dopo Compilazione)

```bash
# Test singolo
./redundancy_checker test/domain_redundant.txt

# Test con grep per validare output
./redundancy_checker test/domain_redundant.txt | grep "redundant"

# Test tutti
for f in test/*.txt; do
    echo "Testing $f..."
    ./redundancy_checker "$f"
done
```


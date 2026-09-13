#!/bin/bash
# Script esecuzione per Linux/macOS
# Utilizzo: chmod +x run_tests.sh && ./run_tests.sh

BINARY="./redundancy_checker"
TEST_DIR="test"
OUT_DIR="out"

if [ ! -f "$BINARY" ]; then
    echo "Error: $BINARY not found. Please compile first with: make"
    exit 1
fi

mkdir -p "$OUT_DIR"

echo ""
echo "============================================================"
echo "CUDA Redundancy Elimination - Test Suite"
echo "============================================================"
echo ""

# Test 1: Domain Redundant
echo "Test 1: domain_redundant.txt"
echo "============================================================"
$BINARY $TEST_DIR/domain_redundant.txt | tee "$OUT_DIR/domain_redundant_out.txt"
echo ""

# Test 2: Pairwise + Domain Redundant
echo "Test 2: one_redundant.txt"
echo "============================================================"
$BINARY $TEST_DIR/one_redundant.txt | tee "$OUT_DIR/one_redundant_out.txt"
echo ""

# Test 3: Not Redundant
echo "Test 3: not_redundant.txt"
echo "============================================================"
$BINARY $TEST_DIR/not_redundant.txt | tee "$OUT_DIR/not_redundant_out.txt"
echo ""

# Test 4: Hidden Redundancy
echo "Test 4: hidden_redundancy.txt"
echo "============================================================"
$BINARY $TEST_DIR/hidden_redundancy.txt | tee "$OUT_DIR/hidden_redundancy_out.txt"
echo ""

# Test 5: Mutual Implication (tie-break)
echo "Test 5: mutual_implication.txt"
echo "============================================================"
$BINARY $TEST_DIR/mutual_implication.txt | tee "$OUT_DIR/mutual_implication_out.txt"
echo ""

# Test 6: Nonzero Lower Bounds
echo "Test 6: lower_bound_redundancy.txt"
echo "============================================================"
$BINARY $TEST_DIR/lower_bound_redundancy.txt | tee "$OUT_DIR/lower_bound_redundancy_out.txt"
echo ""

echo "============================================================"
echo "All test outputs saved to $OUT_DIR/"
echo "============================================================"

# Eseguire la validazione automatica con Python se disponibile
if command -v python3 &> /dev/null; then
    echo ""
    echo "Running automated validation..."
    python3 validate_tests.py --binary "$BINARY" --test-dir "$TEST_DIR"
    exit_code=$?
    exit $exit_code
elif command -v python &> /dev/null; then
    echo ""
    echo "Running automated validation..."
    python validate_tests.py --binary "$BINARY" --test-dir "$TEST_DIR"
    exit_code=$?
    exit $exit_code
else
    echo ""
    echo "Python not found. Manual validation of outputs required."
    exit 0
fi

#!/usr/bin/env python3
"""
Test validation script for Domain Redundancy Kernel
Valida i risultati dei test cases contro i valori attesi.
"""

import subprocess
import re
import sys
from pathlib import Path


class TestValidator:
    def __init__(self, binary_path="./redundancy_checker", test_dir="test"):
        self.binary = binary_path
        self.test_dir = Path(test_dir)
        self.results = {}

    def run_test(self, test_file):
        """Esegue il test e cattura l'output."""
        test_path = self.test_dir / test_file
        if not test_path.exists():
            print(f"❌ File non trovato: {test_path}")
            return None

        try:
            result = subprocess.run(
                [self.binary, str(test_path)],
                capture_output=True,
                text=True,
                timeout=10
            )
            return result.stdout + result.stderr
        except subprocess.TimeoutExpired:
            print(f"❌ Timeout su {test_file}")
            return None
        except FileNotFoundError:
            print(f"❌ Binario non trovato: {self.binary}")
            return None

    def parse_redundancy(self, output):
        """Estrae i vincoli marcati come ridondanti."""
        redundant = []
        
        # Pattern: "   [i]: REDUNDANT" oppure "   [i]: NOT redundant"
        pattern = r'\s+\[(\d+)\]:\s+(REDUNDANT|NOT redundant)'
        for match in re.finditer(pattern, output):
            idx = int(match.group(1))
            status = match.group(2)
            if status == "REDUNDANT":
                redundant.append(idx)
        
        return redundant

    def parse_total_redundant(self, output):
        """Estrae il count totale di vincoli ridondanti."""
        pattern = r'Total redundant inequalities:\s*(\d+)\s*/\s*(\d+)'
        match = re.search(pattern, output)
        if match:
            return int(match.group(1)), int(match.group(2))
        return None, None

    def validate_test(self, test_name, test_file, expected_redundant, expected_total):
        """Valida un singolo test."""
        print(f"\n{'='*60}")
        print(f"Test: {test_name}")
        print(f"File: {test_file}")
        print(f"{'='*60}")

        output = self.run_test(test_file)
        if output is None:
            return False

        print(output)

        # Estrai risultati
        redundant = self.parse_redundancy(output)
        total_red, total = self.parse_total_redundant(output)

        print(f"\n📊 Risultati Osservati:")
        print(f"  - Vincoli ridondanti: {redundant}")
        print(f"  - Total: {total_red} / {total}")

        print(f"\n📋 Valori Attesi:")
        print(f"  - Vincoli ridondanti: {expected_redundant}")
        print(f"  - Total: {len(expected_redundant)} / {expected_total}")

        # Validazione
        success = True
        if redundant != expected_redundant:
            print(f"\n❌ MISMATCH negli indici ridondanti!")
            print(f"   Atteso: {expected_redundant}")
            print(f"   Osservato: {redundant}")
            success = False

        if total_red != len(expected_redundant):
            print(f"\n❌ MISMATCH nel count di ridondanti!")
            print(f"   Atteso: {len(expected_redundant)}")
            print(f"   Osservato: {total_red}")
            success = False

        if total != expected_total:
            print(f"\n❌ MISMATCH nel totale di vincoli!")
            print(f"   Atteso: {expected_total}")
            print(f"   Osservato: {total}")
            success = False

        if success:
            print(f"\n✅ TEST PASSATO!")
        else:
            print(f"\n❌ TEST FALLITO!")

        return success

    def run_all_tests(self):
        """Esegue tutti i test case."""
        tests = [
            ("Test 1: Domain Redundant", "domain_redundant.txt", [0, 1], 2),
            ("Test 2: One Redundant (Pairwise)", "one_redundant.txt", [0, 2], 3),
            ("Test 3: Not Redundant", "not_redundant.txt", [], 2),
            ("Test 4: Hidden Redundancy", "hidden_redundancy.txt", [0, 1, 2], 3),
        ]

        results = []
        for test_name, test_file, expected_redundant, expected_total in tests:
            passed = self.validate_test(test_name, test_file, expected_redundant, expected_total)
            results.append((test_name, passed))

        # Riassunto finale
        print(f"\n\n{'='*60}")
        print(f"RIASSUNTO FINALE")
        print(f"{'='*60}")
        
        passed_count = sum(1 for _, p in results if p)
        total_count = len(results)
        
        for test_name, passed in results:
            status = "✅ PASS" if passed else "❌ FAIL"
            print(f"{status}  {test_name}")

        print(f"\nPunteggio: {passed_count}/{total_count}")
        
        if passed_count == total_count:
            print("🎉 TUTTI I TEST PASSATI!")
            return 0
        else:
            print(f"⚠️  {total_count - passed_count} test falliti")
            return 1


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Validazione test suite per Domain Redundancy Kernel"
    )
    parser.add_argument(
        "--binary",
        default="./redundancy_checker",
        help="Path al binario (default: ./redundancy_checker)"
    )
    parser.add_argument(
        "--test-dir",
        default="test",
        help="Directory con i test files (default: test)"
    )

    args = parser.parse_args()

    validator = TestValidator(binary_path=args.binary, test_dir=args.test_dir)
    exit_code = validator.run_all_tests()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

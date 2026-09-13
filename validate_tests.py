#!/usr/bin/env python3
"""
Validazione automatica della suite di test.

Esegue il binario sui casi in test/ e confronta le disequazioni marcate come
ridondanti con gli esiti attesi, noti a priori: i casi sono abbastanza piccoli
da poter calcolare la ridondanza "vera" applicando la definizione, cioe'
enumerando i punti interi del dominio e verificando che l'insieme ammissibile
non cambi rimuovendo insieme tutte le disequazioni marcate, e che dopo non se
ne possa rimuovere nessun'altra. Il controllo non va fatto una disequazione
alla volta: due disequazioni identiche sono eliminabili singolarmente, ma non
entrambe.

Funziona con qualunque variante del programma (CUDA, warp shuffle, CPU
sequenziale, OpenMP) perche' tutte producono lo stesso formato di output:

    python validate_tests.py --binary ./redundancy_checker_omp

Exit code: 0 se tutti i test passano, 1 altrimenti (utile in automazione).
"""

import subprocess
import re
import sys
from pathlib import Path


class TestValidator:
    def __init__(self, binary_path="./redundancy_checker", test_dir="test"):
        self.binary = binary_path
        self.test_dir = Path(test_dir)

    def run_test(self, test_file):
        """Esegue il binario su un singolo caso di test e ne cattura l'output."""
        test_path = self.test_dir / test_file
        if not test_path.exists():
            print(f"❌ File not found: {test_path}")
            return None

        try:
            result = subprocess.run(
                [self.binary, str(test_path)],
                capture_output=True,
                text=True,
                timeout=10
            )
            # Uniamo stdout e stderr: gli errori del binario vanno comunque mostrati
            return result.stdout + result.stderr
        except subprocess.TimeoutExpired:
            print(f"❌ Timeout on {test_file}")
            return None
        except FileNotFoundError:
            print(f"❌ Binary not found: {self.binary}")
            return None

    def parse_redundancy(self, output):
        """Estrae gli indici delle disequazioni ridondanti dalla riga
        'Redundant inequalities indices: ...' stampata dal programma."""
        match = re.search(r'Redundant inequalities indices:\s*(.+)', output)
        if not match:
            return []
        line = match.group(1).strip()
        # Il programma stampa "None" quando non trova nessuna ridondanza
        if line.lower().startswith("none"):
            return []
        return [int(x) for x in re.findall(r'\d+', line)]

    def parse_total_redundant(self, output):
        """Estrae il conteggio dei ridondanti e il totale delle disequazioni."""
        pattern = r'Total redundant inequalities:\s*(\d+)\s*/\s*(\d+)'
        match = re.search(pattern, output)
        if match:
            return int(match.group(1)), int(match.group(2))
        return None, None

    def validate_test(self, test_name, test_file, expected_redundant, expected_total):
        """Confronta l'esito di un singolo test con i valori attesi.

        Verifica tre cose separatamente, cosi' un eventuale disallineamento
        dice subito di che natura e': gli indici esatti, il loro numero e il
        totale delle disequazioni lette dal file."""
        print(f"\n{'='*60}")
        print(f"Test: {test_name}")
        print(f"File: {test_file}")
        print(f"{'='*60}")

        output = self.run_test(test_file)
        if output is None:
            return False

        print(output)

        # Estrazione dei risultati osservati
        redundant = self.parse_redundancy(output)
        total_red, total = self.parse_total_redundant(output)

        print(f"\n📊 Observed results:")
        print(f"  - Redundant inequalities: {redundant}")
        print(f"  - Total: {total_red} / {total}")

        print(f"\n📋 Expected results:")
        print(f"  - Redundant inequalities: {expected_redundant}")
        print(f"  - Total: {len(expected_redundant)} / {expected_total}")

        # Validazione
        success = True
        if redundant != expected_redundant:
            print(f"\n❌ MISMATCH in redundant indices!")
            print(f"   Expected: {expected_redundant}")
            print(f"   Observed: {redundant}")
            success = False

        if total_red != len(expected_redundant):
            print(f"\n❌ MISMATCH in redundant count!")
            print(f"   Expected: {len(expected_redundant)}")
            print(f"   Observed: {total_red}")
            success = False

        if total != expected_total:
            print(f"\n❌ MISMATCH in total number of inequalities!")
            print(f"   Expected: {expected_total}")
            print(f"   Observed: {total}")
            success = False

        if success:
            print(f"\n✅ TEST PASSED!")
        else:
            print(f"\n❌ TEST FAILED!")

        return success

    def run_all_tests(self):
        """Esegue tutti i casi di test e stampa il riepilogo finale.

        Gli esiti attesi sono codificati qui sotto: per ciascun file, la lista
        degli indici che devono risultare ridondanti e il numero totale di
        disequazioni contenute nel file."""
        tests = [
            ("Test 1: Domain Redundant", "domain_redundant.txt", [1], 2),
            # D0 e' implicata da D1 (pairwise), D2 (x1 >= 0) e' garantita dal solo dominio
            ("Test 2: Pairwise + Domain Redundant", "one_redundant.txt", [0, 2], 3),
            ("Test 3: Not Redundant", "not_redundant.txt", [], 4),
            ("Test 4: Hidden Redundancy", "hidden_redundancy.txt", [0], 2),
            # Due disequazioni identiche: il test scatta in entrambe le direzioni,
            # quindi esercita il tie-break che conserva sempre l'indice minore
            ("Test 5: Mutual Implication (tie-break)", "mutual_implication.txt", [1], 2),
            # Lower bound non nulli: D1 (x0 >= 3) e' garantita dal dominio solo grazie
            # a l0 = 3, D0 e' implicata da D2 solo grazie a l1 = 2 (negli altri casi i
            # contributi con l_k non cambiano mai l'esito). D0 ha indice minore di D2
            # ma l'implicazione non e' mutua: va marcata comunque
            ("Test 6: Nonzero Lower Bounds", "lower_bound_redundancy.txt", [0, 1], 3),
        ]

        results = []
        for test_name, test_file, expected_redundant, expected_total in tests:
            passed = self.validate_test(test_name, test_file, expected_redundant, expected_total)
            results.append((test_name, passed))

        # Riepilogo finale
        print(f"\n\n{'='*60}")
        print(f"FINAL SUMMARY")
        print(f"{'='*60}")

        passed_count = sum(1 for _, p in results if p)
        total_count = len(results)

        for test_name, passed in results:
            status = "✅ PASS" if passed else "❌ FAIL"
            print(f"{status}  {test_name}")

        print(f"\nScore: {passed_count}/{total_count}")

        if passed_count == total_count:
            print("🎉 ALL TESTS PASSED!")
            return 0
        else:
            print(f"⚠️  {total_count - passed_count} test(s) failed")
            return 1


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Validate the test suite against the expected results"
    )
    parser.add_argument(
        "--binary",
        default="./redundancy_checker",
        help="Path to the executable (default: ./redundancy_checker)"
    )
    parser.add_argument(
        "--test-dir",
        default="test",
        help="Directory containing the test files (default: test)"
    )

    args = parser.parse_args()

    validator = TestValidator(binary_path=args.binary, test_dir=args.test_dir)
    exit_code = validator.run_all_tests()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

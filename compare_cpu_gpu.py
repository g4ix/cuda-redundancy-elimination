#!/usr/bin/env python3
"""
Confronto CPU/GPU sugli indici delle disequazioni ridondanti.

I CSV dei benchmark salvano solo il numero di ridondanti: questo script esegue
la baseline sequenziale e una o piu' varianti GPU sugli stessi file e
confronta, file per file, gli indici marcati come ridondanti.

Di default usa le suite benchmark_small e benchmark_large (R <= 5). Passando
anche benchmark/benchmark_vars (R fino a 64) il confronto esegue pure le tile
multiple del kernel pairwise (R > 16), il passo k += 32 del kernel di dominio
e le tile multiple della trasposizione (R > 32).

Coefficienti, termini noti e bound sono interi piccoli, quindi le somme in
float sono esatte su entrambe le piattaforme: gli indici devono coincidere
esattamente, senza tolleranze.

Utilizzo (dopo make both e make cpu):

    python compare_cpu_gpu.py --binary ./redundancy_checker --binary ./redundancy_checker_shfl

Exit code: 0 se tutti i confronti coincidono, 1 altrimenti.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from validate_tests import TestValidator

DEFAULT_INPUTS = ["benchmark/benchmark_small", "benchmark/benchmark_large"]


def collect_inputs(paths):
    """Espande le directory nei file .txt che contengono, in ordine alfabetico."""
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files.extend(sorted(p.glob("*.txt")))
        elif p.is_file():
            files.append(p)
        else:
            print(f"❌ Input not found: {p}")
            sys.exit(2)
    return files


def run(binary, path, parser):
    """Esegue un binario su un file e restituisce ((indici, totale), None)
    oppure (None, messaggio di errore)."""
    try:
        result = subprocess.run([binary, str(path)], capture_output=True, text=True, timeout=600)
    except FileNotFoundError:
        return None, f"binary not found: {binary}"
    except subprocess.TimeoutExpired:
        return None, "timeout"
    if result.returncode != 0:
        return None, f"exit code {result.returncode}: {result.stderr.strip()[-200:]}"

    # Stesso parsing di validate_tests.py: tutte le varianti stampano lo stesso formato
    _, total = parser.parse_total_redundant(result.stdout)
    if total is None:
        return None, "summary not found in output"
    return (parser.parse_redundancy(result.stdout), total), None


def main():
    ap = argparse.ArgumentParser(
        description="Compare the redundant indices of the CPU baseline and the GPU variants"
    )
    ap.add_argument(
        "--reference",
        default="./redundancy_checker_cpu",
        help="Reference executable (default: ./redundancy_checker_cpu)"
    )
    ap.add_argument(
        "--binary",
        action="append",
        help="Executable to compare against the reference, repeatable (default: ./redundancy_checker)"
    )
    ap.add_argument(
        "inputs",
        nargs="*",
        default=DEFAULT_INPUTS,
        help="Input files or directories (default: benchmark_small and benchmark_large)"
    )
    args = ap.parse_args()
    binaries = args.binary or ["./redundancy_checker"]

    parser = TestValidator()
    files = collect_inputs(args.inputs)
    failures = 0

    for path in files:
        ref, err = run(args.reference, path, parser)
        if err:
            print(f"❌ {path}: reference failed ({err})")
            failures += len(binaries)
            continue
        ref_indices, total = ref

        for binary in binaries:
            got, err = run(binary, path, parser)
            if err:
                print(f"❌ {path} [{binary}]: {err}")
                failures += 1
            elif got != ref:
                # Mostriamo solo i primi indici discordanti: bastano per il debug
                only_ref = sorted(set(ref_indices) - set(got[0]))[:10]
                only_bin = sorted(set(got[0]) - set(ref_indices))[:10]
                print(f"❌ {path} [{binary}]: {len(got[0])}/{got[1]} vs reference {len(ref_indices)}/{total}"
                      f"  only reference: {only_ref}  only binary: {only_bin}")
                failures += 1
            else:
                print(f"✅ {path} [{binary}]: {len(ref_indices)}/{total} redundant, same indices")

    checks = len(files) * len(binaries)
    print(f"\n{checks - failures}/{checks} comparisons match")
    if failures == 0:
        print("🎉 CPU AND GPU MARK THE SAME INEQUALITIES")
    sys.exit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()

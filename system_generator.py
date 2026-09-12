#!/usr/bin/env python3
"""
Generatore dei dataset usati nei benchmark.

Produce file system_M{m}_N{n}.txt contenenti sistemi casuali di disequazioni
lineari, nel formato letto dal programma. Indicando liste di valori per
--vars e --inequalities genera tutte le combinazioni, cioe' un'intera suite
con un solo comando:

    python system_generator.py --vars 2,3,4,5 --inequalities 16,32,64,128,256,512 --seed 42

L'opzione --seed e' essenziale per la riproducibilita': a parita' di seme i
file prodotti sono identici byte per byte su qualunque macchina, quindi i
dataset non vanno distribuiti insieme ai risultati, basta rigenerarli.

Gli intervalli dei valori (--coeff-range, --rhs-range, --domain-range) vanno
mantenuti contenuti: i calcoli avvengono in virgola mobile a singola
precisione, che rappresenta esattamente gli interi solo fino a 2^24.
"""

import random
import argparse
from typing import Optional, List
import os
import sys


def generate_system(
        n: int,
        m: int,
        filename: str,
        *,
        coeff_min: int = -10,
        coeff_max: int = 10,
        rhs_min: int = -20,
        rhs_max: int = 20,
        domain_min: int = -10,
        domain_max: int = 10,
        sparsity: float = 0.0,
) -> None:
        """
        Genera un sistema casuale di n disequazioni in m variabili e lo scrive
        su file nel formato atteso dal programma:
          - prima riga: "n m";
          - n righe: m coefficienti seguiti dal termine noto;
          - m righe: estremi inferiore e superiore del dominio di ogni variabile.

        Nota: il sistema generato non e' garantito ammissibile (si veda la
        discussione sui sistemi non ammissibili nella relazione).
        """
        if m < 1 or n < 1:
                raise ValueError("N and M must be >= 1")

        with open(filename, "w", encoding="utf-8") as f:
                # Intestazione: numero di disequazioni e di variabili
                f.write(f"{n} {m}\n")
                # Le N disequazioni, una per riga
                for _ in range(n):
                        # Rigenera la riga se escono coefficienti tutti nulli:
                        # una disequazione 0 >= c sarebbe degenere
                        while True:
                                coeffs = []
                                for _ in range(m):
                                        if random.random() < sparsity:
                                                coeffs.append(0)
                                        else:
                                                coeffs.append(random.randint(coeff_min, coeff_max))
                                if any(c != 0 for c in coeffs):
                                        break
                        rhs = random.randint(rhs_min, rhs_max)
                        f.write(" ".join(map(str, coeffs)) + f" {rhs}\n")

                # I vincoli di dominio, uno per variabile: estraiamo due valori
                # e li ordiniamo, cosi' il lower bound non supera mai l'upper
                for _ in range(m):
                        d1 = random.randint(domain_min, domain_max)
                        d2 = random.randint(domain_min, domain_max)
                        f.write(f"{min(d1, d2)} {max(d1, d2)}\n")


def parse_int_list(s: Optional[str], default: List[int]) -> List[int]:
        if s is None:
                return default
        try:
                return [int(x) for x in s.split(",") if x.strip()]
        except Exception:
                raise argparse.ArgumentTypeError("A comma-separated list of integers is required")


def main(argv: Optional[List[str]] = None) -> None:
        parser = argparse.ArgumentParser(description="Random generator of linear inequality systems for benchmarking")
        parser.add_argument("--output-dir", "-o", default="benchmark/benchmark_small", help="Output directory")
        parser.add_argument("--vars", help="Comma-separated list of variable counts (e.g. 2,3,4)")
        parser.add_argument(
                "--inequalities",
                help="Comma-separated list of inequality counts (e.g. 16,32,64)",
        )
        parser.add_argument("--seed", type=int, help="Random seed (for reproducibility)")
        parser.add_argument("--sparsity", type=float, default=0.0, help="Probability that a coefficient is zero")
        parser.add_argument("--coeff-range", default="-10,10", help="Coefficient range: min,max")
        parser.add_argument("--rhs-range", default="-20,20", help="Right-hand side range: min,max")
        parser.add_argument("--domain-range", default="-10,10", help="Variable domain range: min,max")
        parser.add_argument("--single", help="Generate a single file, format M{m}:N{n} (e.g. M2:N16)")

        args = parser.parse_args(argv)

        if args.seed is not None:
                random.seed(args.seed)

        output_dir = args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        default_vars = [2, 3, 4, 5]
        default_ineq = [16, 32, 64, 128, 256, 512]

        num_vars = parse_int_list(args.vars, default_vars)
        num_inequalities = parse_int_list(args.inequalities, default_ineq)

        try:
                coeff_min, coeff_max = [int(x) for x in args.coeff_range.split(",")]
                rhs_min, rhs_max = [int(x) for x in args.rhs_range.split(",")]
                domain_min, domain_max = [int(x) for x in args.domain_range.split(",")]
        except Exception:
                print("Error: malformed range. Use the format min,max", file=sys.stderr)
                sys.exit(2)

        if args.single:
                # Formato atteso: M{m}:N{n} oppure m:n
                token = args.single.replace("M", "").replace("N", "")
                if ":" not in token:
                        print("--single requires the format M{m}:N{n} (e.g. M2:N16)", file=sys.stderr)
                        sys.exit(2)
                m_str, n_str = token.split(":", 1)
                try:
                        m = int(m_str)
                        n = int(n_str)
                except ValueError:
                        print("Numeric values expected in --single", file=sys.stderr)
                        sys.exit(2)
                filename = os.path.join(output_dir, f"system_M{m:02d}_N{n:03d}.txt")
                generate_system(
                        n,
                        m,
                        filename,
                        coeff_min=coeff_min,
                        coeff_max=coeff_max,
                        rhs_min=rhs_min,
                        rhs_max=rhs_max,
                        domain_min=domain_min,
                        domain_max=domain_max,
                        sparsity=args.sparsity,
                )
                print(f"Generated: {filename}")
                return

        for m in num_vars:
                for n in num_inequalities:
                        filename = os.path.join(output_dir, f"system_M{m:02d}_N{n:03d}.txt")
                        generate_system(
                                n,
                                m,
                                filename,
                                coeff_min=coeff_min,
                                coeff_max=coeff_max,
                                rhs_min=rhs_min,
                                rhs_max=rhs_max,
                                domain_min=domain_min,
                                domain_max=domain_max,
                                sparsity=args.sparsity,
                        )
                        print(f"Generated: {filename}")


if __name__ == "__main__":
        main()
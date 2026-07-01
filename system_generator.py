#!/usr/bin/env python3
import random
import argparse
from typing import Sequence, Optional, List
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
        Genera un sistema di disequazioni lineari in due possibili formati:
        - machine (default): prima riga "n m", poi n righe con m coefficienti + rhs,
          quindi m righe con gli intervalli di dominio (due numeri per riga).
        - human (se `human=True`): file leggibile con disequazioni in notazione simbolica
        """
        if m < 1 or n < 1:
                raise ValueError("N e M devono essere >= 1")

        with open(filename, "w", encoding="utf-8") as f:
                # machine-friendly format (compatibile con la versione precedente)
                f.write(f"{n} {m}\n")
                # N disequazioni
                for _ in range(n):
                        # genera coefficiente non tutti zero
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

                # M vincoli di dominio per le variabili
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
                raise argparse.ArgumentTypeError("Lista interi separati da virgola richiesta")


def main(argv: Optional[List[str]] = None) -> None:
        parser = argparse.ArgumentParser(description="Generatore di sistemi di disequazioni per benchmark")
        parser.add_argument("--output-dir", "-o", default="benchmark/benchmark_small", help="Directory di output")
        parser.add_argument("--vars", help="Lista di numeri di variabili separati da virgola (es: 2,3,4)")
        parser.add_argument(
                "--inequalities",
                help="Lista di numeri di disequazioni separati da virgola (es: 16,32,64)",
        )
        parser.add_argument("--seed", type=int, help="Seed casuale (per ripetibilità)")
        parser.add_argument("--sparsity", type=float, default=0.0, help="Probabilità che un coefficiente sia zero")
        parser.add_argument("--coeff-range", default="-10,10", help="Intervallo coeff: min,max")
        parser.add_argument("--rhs-range", default="-20,20", help="Intervallo RHS: min,max")
        parser.add_argument("--domain-range", default="-10,10", help="Intervallo dominio: min,max")
        parser.add_argument("--single", help="Genera un singolo file: formato M{m}:N{n} (es: M2:N16)")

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
                print("Errore: intervalli malformati. Usare il formato min,max", file=sys.stderr)
                sys.exit(2)

        if args.single:
                # formato atteso M{m}:N{n} o m:n
                token = args.single.replace("M", "").replace("N", "")
                if ":" not in token:
                        print("--single richiede formato M{m}:N{n} (es M2:N16)", file=sys.stderr)
                        sys.exit(2)
                m_str, n_str = token.split(":", 1)
                try:
                        m = int(m_str)
                        n = int(n_str)
                except ValueError:
                        print("Valori numerici attesi in --single", file=sys.stderr)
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
                print(f"Generato: {filename}")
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
                        print(f"Generato: {filename}")


if __name__ == "__main__":
        main()
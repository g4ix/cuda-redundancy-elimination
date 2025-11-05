import random
import argparse
from typing import Sequence
import os

#!/usr/bin/env python3

def format_inequality(coeffs: Sequence[int], rhs: int) -> str:
        # costruisce una stringa tipo "3x1 - 2x2 + x3 >= 5"
        terms = []
        for j, c in enumerate(coeffs, start=1):
                if c == 0:
                        continue
                sign = '-' if c < 0 else '+'
                abs_c = abs(c)
                term = f"{abs_c}x{j}" if abs_c != 1 else f"x{j}"
                terms.append((sign, term))
        if not terms:
                # non dovrebbe succedere perché garantiamo almeno un coeff != 0
                left = "0"
        else:
                left = ""
                for i, (sign, term) in enumerate(terms):
                        if i == 0:
                                left += f"-{term}" if sign == '-' else term
                        else:
                                left += f" {sign} {term}"
        return f"{left} >= {rhs}"

def generate_system(n: int, m: int, filename: str) -> None:
        """
        Genera un sistema di disequazioni lineari con parametri fissi.
        """
        coeff_min, coeff_max = -10, 10
        rhs_min, rhs_max = -20, 20
        domain_min, domain_max = -10, 10
        sparsity = 0.0 # Nessuna sparsità di default

        if m < 1 or n < 1:
                raise ValueError("N e M devono essere >= 1")

        with open(filename, "w", encoding="utf-8") as f:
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

def main():
        """
        Genera una suite di file di test con diverse combinazioni di N e M.
        """
        output_dir = "benchmark"
        if not os.path.exists(output_dir):
                os.makedirs(output_dir)

        num_vars = [2, 3, 4, 5]
        num_inequalities = [16, 32, 64, 128, 256, 512]

        for m in num_vars:
                for n in num_inequalities:
                        # Il formato M{m:02d} e N{n:03d} assicura l'ordinamento alfabetico
                        # es: system_M02_N016.txt, system_M02_N032.txt
                        filename = os.path.join(output_dir, f"system_M{m:02d}_N{n:03d}.txt")
                        generate_system(n, m, filename)
                        print(f"Generato: {filename}")

if __name__ == "__main__":
        main()
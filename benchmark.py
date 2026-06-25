#!/usr/bin/env python3
"""
Benchmark e confronto tra macchine per redundancy_checker.

Due modalita':

  1) Raccolta dati su QUESTA macchina (da lanciare su ognuna delle macchine):
         python benchmark.py --machine rtx2060
     Esegue il binario su tutti i benchmark/system_*.txt e salva
     results/benchmark_<machine>.csv  (solo libreria standard, niente dipendenze).

  2) Grafici di confronto (da lanciare UNA volta, dopo aver raccolto i CSV):
         python benchmark.py --plots
     Carica tutti i results/benchmark_*.csv e produce i grafici in plots/
     piu' la tabella results/tabella_tempi.tex  (richiede pandas, matplotlib, seaborn).
"""

import os
import re
import csv
import glob
import argparse
import platform
import statistics
import subprocess

BENCHMARK_DIR = "benchmark"
RESULTS_DIR = "results"
PLOTS_DIR = "plots"


def find_binary():
    for c in ["./redundancy_checker", "redundancy_checker",
              "./redundancy_checker.exe", "redundancy_checker.exe"]:
        if os.path.exists(c):
            return c
    return "redundancy_checker.exe" if platform.system() == "Windows" else "./redundancy_checker"


def parse_output(output):
    m_nm = re.search(r"Number of inequalities: (\d+).*?Number of variables: (\d+)", output, re.DOTALL)
    m_time = re.search(r"Total elapsed time \(GPU computation\): ([\d.]+) ms", output)
    m_red = re.search(r"Total redundant inequalities: (\d+) / (\d+)", output)
    m_mem = re.search(r"GPU memory usage: (\d+) B", output)
    if not (m_nm and m_time and m_red and m_mem):
        return None
    return {
        "N": int(m_nm.group(1)),
        "M": int(m_nm.group(2)),
        "Time_ms": float(m_time.group(1)),
        "Redundant": int(m_red.group(1)),
        "Total": int(m_red.group(2)),
        "Memory_Bytes": int(m_mem.group(1)),
    }


def run_benchmarks(machine, binary, benchmark_dir, repeats):
    if not os.path.exists(binary):
        raise SystemExit(f"Binario '{binary}' non trovato: compila prima con 'make'.")
    files = sorted(f for f in os.listdir(benchmark_dir)
                   if f.startswith("system_") and f.endswith(".txt"))
    if not files:
        raise SystemExit(f"Nessun file system_*.txt in '{benchmark_dir}'.")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    for f in files:
        path = os.path.join(benchmark_dir, f)
        times, parsed = [], None
        for _ in range(repeats):
            res = subprocess.run([binary, path], capture_output=True, text=True)
            p = parse_output(res.stdout)
            if p is None:
                print(f"  [WARN] parsing fallito per {f}")
                break
            parsed = p
            times.append(p["Time_ms"])
        if parsed is None or not times:
            continue
        parsed["Time_ms"] = statistics.median(times)
        parsed["Machine"] = machine
        rows.append(parsed)
        print(f"  {f}: N={parsed['N']} M={parsed['M']} -> {parsed['Time_ms']:.3f} ms")

    cols = ["Machine", "N", "M", "Time_ms", "Redundant", "Total", "Memory_Bytes"]
    out_csv = os.path.join(RESULTS_DIR, f"benchmark_{machine}.csv")
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in cols})
    print(f"\nSalvato: {out_csv}  ({len(rows)} righe)")


def make_plots():
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    os.makedirs(PLOTS_DIR, exist_ok=True)

    csv_files = sorted(glob.glob(os.path.join(RESULTS_DIR, "benchmark_*.csv")))
    if not csv_files:
        raise SystemExit("Nessun benchmark_*.csv in results/. Lancia prima --machine su ogni macchina.")
    print("CSV trovati:", csv_files)

    df = pd.concat([pd.read_csv(c) for c in csv_files], ignore_index=True)
    df["Memory_MB"] = df["Memory_Bytes"] / (1024 * 1024)
    df = df.sort_values(["Machine", "M", "N"]).reset_index(drop=True)

    # Grafico 1: tempi per macchina
    g = sns.relplot(data=df, x="N", y="Time_ms", hue="Machine", col="M", col_wrap=2,
                    kind="line", marker="o", linewidth=2, height=4, aspect=1.3,
                    facet_kws={"sharey": False})
    g.set_axis_labels("Numero di disequazioni (N)", "Tempo (ms)")
    g.set_titles("M = {col_name} variabili")
    g.fig.suptitle("Tempi di esecuzione GPU per macchina", y=1.03, fontsize=15)
    g.savefig(os.path.join(PLOTS_DIR, "confronto_tempi_macchine.png"), dpi=300, bbox_inches="tight")
    plt.close(g.fig)

    # Grafico 2: speedup
    df["Time_slowest"] = df.groupby(["N", "M"])["Time_ms"].transform("max")
    df["Speedup"] = df["Time_slowest"] / df["Time_ms"]
    g = sns.relplot(data=df, x="N", y="Speedup", hue="Machine", col="M", col_wrap=2,
                    kind="line", marker="o", linewidth=2, height=4, aspect=1.3)
    g.set_axis_labels("Numero di disequazioni (N)", "Speedup (vs GPU piu lenta)")
    g.set_titles("M = {col_name} variabili")
    g.fig.suptitle("Speedup relativo tra le macchine", y=1.03, fontsize=15)
    g.savefig(os.path.join(PLOTS_DIR, "confronto_speedup_macchine.png"), dpi=300, bbox_inches="tight")
    plt.close(g.fig)

    avg = df.groupby("Machine")["Speedup"].mean().sort_values()
    plt.figure(figsize=(8, 4))
    sns.barplot(x=avg.values, y=avg.index, palette="viridis")
    plt.xlabel("Speedup medio (vs GPU piu lenta)")
    plt.ylabel("")
    plt.title("Speedup medio per macchina")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "speedup_medio.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Grafico 3: memoria (uguale su tutte le macchine)
    mem = df.drop_duplicates(["N", "M"])[["N", "M", "Memory_MB"]].sort_values(["M", "N"])
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=mem, x="N", y="Memory_MB", hue="M", marker="s", palette="tab10", linewidth=2)
    plt.title("Occupazione di memoria GPU vs N")
    plt.xlabel("Numero di disequazioni (N)")
    plt.ylabel("Memoria (MB)")
    plt.legend(title="Variabili (M)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "memoria_vs_N.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Tabella riassuntiva + LaTeX
    pivot = df.pivot_table(index=["M", "N"], columns="Machine", values="Time_ms").round(3)
    pivot.to_csv(os.path.join(RESULTS_DIR, "summary_times_ms.csv"))
    with open(os.path.join(RESULTS_DIR, "tabella_tempi.tex"), "w") as fh:
        fh.write(pivot.to_latex(na_rep="-",
                                caption="Tempi di esecuzione (ms) per configurazione hardware.",
                                label="tab:tempi"))
    print(f"Grafici in {PLOTS_DIR}/ ; tabella in {RESULTS_DIR}/tabella_tempi.tex")


def main():
    ap = argparse.ArgumentParser(description="Benchmark redundancy_checker e confronto tra macchine.")
    ap.add_argument("--machine", help="Nome della macchina corrente (es. rtx2060). Avvia la raccolta dati.")
    ap.add_argument("--plots", action="store_true", help="Genera i grafici di confronto da tutti i CSV in results/.")
    ap.add_argument("--binary", default=None, help="Path al binario (default: auto).")
    ap.add_argument("--benchmark-dir", default=BENCHMARK_DIR)
    ap.add_argument("--repeats", type=int, default=3, help="Ripetizioni per file (mediana). Default 3.")
    args = ap.parse_args()

    if args.plots:
        make_plots()
    elif args.machine:
        binary = args.binary or find_binary()
        print(f"Macchina: {args.machine} | Binario: {binary}")
        run_benchmarks(args.machine, binary, args.benchmark_dir, args.repeats)
    else:
        ap.error("specifica --machine <nome> per raccogliere i dati, oppure --plots per i grafici.")


if __name__ == "__main__":
    main()

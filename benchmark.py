#!/usr/bin/env python3
"""
Benchmark e confronto tra macchine per redundancy_checker.

Due modalita':

  1) Raccolta dati su QUESTA macchina (da lanciare su ognuna delle macchine):
         python benchmark.py --machine rtx2060
     Salva <results-dir>/benchmark_<machine>.csv (solo libreria standard).

  2) Grafici di confronto (UNA volta, dopo aver raccolto i CSV):
         python benchmark.py --plots
     Legge <results-dir>/benchmark_*.csv -> grafici in <plots-dir>/ + tabella LaTeX.
     (richiede pandas, matplotlib, seaborn)

Metrica dei grafici (--metric):
  auto   : usa il tempo kernel se presente, altrimenti il tempo totale (default)
  kernel : forza il tempo dei soli kernel (copre la suite GRANDE, compute-bound)
  total  : forza il tempo end-to-end (copre la suite PICCOLA, overhead-bound)

Esempi:
  Suite GRANDE:  python benchmark.py --plots --results-dir results/results_large --plots-dir plots/plots_large --metric kernel
  Suite PICCOLA: python benchmark.py --plots --results-dir results/results_small --plots-dir plots/plots_small --metric total
"""

import os
import re
import csv
import glob
import math
import argparse
import platform
import statistics
import subprocess


def find_binary():
    for c in ["./redundancy_checker", "redundancy_checker",
              "./redundancy_checker.exe", "redundancy_checker.exe"]:
        if os.path.exists(c):
            return c
    return "redundancy_checker.exe" if platform.system() == "Windows" else "./redundancy_checker"

#traduttore da testo a dizionario di numeri (parsing dell'output del programma)
def parse_output(output):
    m_nm = re.search(r"Number of inequalities: (\d+).*?Number of variables: (\d+)", output, re.DOTALL)
    m_time = re.search(r"Total elapsed time \((?:GPU|CPU) computation\): ([\d.]+) ms", output)
    m_red = re.search(r"Total redundant inequalities: (\d+) / (\d+)", output)
    m_mem = re.search(r"(?:GPU|CPU) memory usage: (\d+) B", output)
    m_k = re.search(r"Kernel time \(ms\): ([\d.]+)", output)
    m_dom = re.search(r"Domain kernel time \(ms\): ([\d.]+)", output)
    if not (m_nm and m_time and m_red and m_mem):
        return None
    return {
        "N": int(m_nm.group(1)),
        "M": int(m_nm.group(2)),
        "Domain_ms": float(m_dom.group(1)) if m_dom else float("nan"),
        "Kernel_ms": float(m_k.group(1)) if m_k else float("nan"),
        "Time_ms": float(m_time.group(1)),
        "Redundant": int(m_red.group(1)),
        "Total": int(m_red.group(2)),
        "Memory_Bytes": int(m_mem.group(1)),
    }


def run_benchmarks(machine, binary, benchmark_dir, results_dir, repeats, threads=None):
    if not os.path.exists(binary):
        raise SystemExit("Binary '%s' not found: build it first with 'make'." % binary)
    if not os.path.isdir(benchmark_dir):
        raise SystemExit("Directory '%s' not found." % benchmark_dir)
    files = sorted(f for f in os.listdir(benchmark_dir)
                   if f.startswith("system_") and f.endswith(".txt"))
    if not files:
        raise SystemExit("No system_*.txt files found in '%s'." % benchmark_dir)

    # Per la variante OpenMP: fissa il numero di thread nell'ambiente del processo
    # figlio, cosi' il comando e' identico su Windows e Linux.
    env = dict(os.environ, OMP_NUM_THREADS=str(threads)) if threads else None

    os.makedirs(results_dir, exist_ok=True)
    rows = []
    for f in files:
        path = os.path.join(benchmark_dir, f)
        ktimes, ttimes, dtimes, parsed = [], [], [], None
        for _ in range(repeats):
            res = subprocess.run([binary, path], capture_output=True, text=True, env=env)
            p = parse_output(res.stdout)
            if p is None:
                print("  [WARN] failed to parse the output of", f)
                break
            parsed = p
            ttimes.append(p["Time_ms"])
            if not math.isnan(p["Kernel_ms"]):
                ktimes.append(p["Kernel_ms"])
            if not math.isnan(p["Domain_ms"]):
                dtimes.append(p["Domain_ms"])
        if parsed is None or not ttimes:
            continue
        parsed["Time_ms"] = statistics.median(ttimes)
        parsed["Kernel_ms"] = statistics.median(ktimes) if ktimes else float("nan")
        parsed["Domain_ms"] = statistics.median(dtimes) if dtimes else float("nan")
        parsed["Machine"] = machine
        rows.append(parsed)
        print("  %s: N=%d M=%d -> domain=%.4f ms, kernel=%.3f ms, total=%.3f ms"
              % (f, parsed["N"], parsed["M"], parsed["Domain_ms"], parsed["Kernel_ms"], parsed["Time_ms"]))

    cols = ["Machine", "N", "M", "Domain_ms", "Kernel_ms", "Time_ms", "Redundant", "Total", "Memory_Bytes"]
    out_csv = os.path.join(results_dir, "benchmark_%s.csv" % machine)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in cols})
    print("\nSaved:", out_csv, "(%d rows)" % len(rows))


def _choose_metric(df, metric_choice):
    import pandas as pd
    def usable(col):
        return col in df.columns and df[col].notna().any()
    if metric_choice == "domain" and usable("Domain_ms"):
        return "Domain_ms", "Tempo kernel dominio (ms)"
    if metric_choice == "kernel" and usable("Kernel_ms"):
        return "Kernel_ms", "Tempo kernel (ms)"
    if metric_choice == "total" and usable("Time_ms"):
        return "Time_ms", "Tempo totale (ms)"
    # auto / fallback
    if usable("Kernel_ms"):
        return "Kernel_ms", "Tempo kernel (ms)"
    return "Time_ms", "Tempo totale (ms)"


def _write_latex_table(pivot, path, metric):
    import pandas as pd
    machines = list(pivot.columns)
    with open(path, "w") as fh:
        fh.write("\\begin{table}[htbp]\n\\centering\n")
        fh.write("\\begin{tabular}{c c %s}\n\\hline\n" % " ".join(["r"] * len(machines)))
        fh.write("M & N & %s \\\\\n\\hline\n" % " & ".join(machines))
        for idx, row in pivot.iterrows():
            m, n = idx
            vals = " & ".join(("%.3f" % row[c]) if pd.notna(row[c]) else "-" for c in machines)
            fh.write("%s & %s & %s \\\\\n" % (m, n, vals))
        fh.write("\\hline\n\\end{tabular}\n")
        # Etichetta italiana: finisce nella caption della tabella, dentro la relazione
        label = {"Kernel_ms": "tempo kernel",
                 "Time_ms": "tempo totale",
                 "Domain_ms": "tempo kernel dominio"}.get(metric, metric)
        fh.write("\\caption{Tempi di esecuzione (ms, %s) per configurazione hardware.}\n" % label)
        fh.write("\\label{tab:tempi}\n\\end{table}\n")


def make_plots(results_dir, plots_dir, metric_choice="auto"):
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    os.makedirs(plots_dir, exist_ok=True)

    csv_files = sorted(glob.glob(os.path.join(results_dir, "benchmark_*.csv")))
    if not csv_files:
        raise SystemExit("No benchmark_*.csv found in %s/. Run --machine first." % results_dir)
    print("CSV files found:", csv_files)

    df = pd.concat([pd.read_csv(c) for c in csv_files], ignore_index=True)
    df["Memory_MB"] = df["Memory_Bytes"] / (1024 * 1024)
    df = df.sort_values(["Machine", "M", "N"]).reset_index(drop=True)

    metric, ylabel = _choose_metric(df, metric_choice)
    print("Metric used for the plots:", metric)

    # Grafico 1: tempi per macchina (log-log: pendenza ~2 mostra l'O(N^2))
    g = sns.relplot(data=df, x="N", y=metric, hue="Machine", col="M", col_wrap=2,
                    kind="line", marker="o", linewidth=2, height=4, aspect=1.3,
                    facet_kws={"sharey": False})
    for ax in g.axes.flat:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
    g.set_axis_labels("Numero di disequazioni (N)", ylabel)
    g.set_titles("M = {col_name} variabili")
    g.fig.suptitle("Tempi per macchina (log-log)", y=1.03, fontsize=15)
    g.savefig(os.path.join(plots_dir, "confronto_tempi_macchine.png"), dpi=300, bbox_inches="tight")
    plt.close(g.fig)

    # Grafico 2: speedup vs GPU piu' lenta
    df["Slowest"] = df.groupby(["N", "M"])[metric].transform("max")
    df["Speedup"] = df["Slowest"] / df[metric]
    g = sns.relplot(data=df, x="N", y="Speedup", hue="Machine", col="M", col_wrap=2,
                    kind="line", marker="o", linewidth=2, height=4, aspect=1.3)
    g.set_axis_labels("Numero di disequazioni (N)", "Speedup (vs macchina piu lenta)")
    g.set_titles("M = {col_name} variabili")
    g.fig.suptitle("Speedup relativo tra le macchine", y=1.03, fontsize=15)
    g.savefig(os.path.join(plots_dir, "confronto_speedup_macchine.png"), dpi=300, bbox_inches="tight")
    plt.close(g.fig)

    avg = df.groupby("Machine")["Speedup"].mean().sort_values()
    plt.figure(figsize=(8, 4))
    sns.barplot(x=avg.values, y=avg.index, palette="viridis")
    plt.xlabel("Speedup medio (vs macchina piu lenta)")
    plt.ylabel("")
    plt.title("Speedup medio per macchina")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "speedup_medio.png"), dpi=300, bbox_inches="tight")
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
    plt.savefig(os.path.join(plots_dir, "memoria_vs_N.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Tabella riassuntiva (CSV) + tabella LaTeX (senza dipendenze extra)
    pivot = df.pivot_table(index=["M", "N"], columns="Machine", values=metric).round(3)
    pivot.to_csv(os.path.join(results_dir, "summary_times_ms.csv"))
    _write_latex_table(pivot, os.path.join(results_dir, "tabella_tempi.tex"), metric)
    print("Plots in %s/ ; table in %s/tabella_tempi.tex (metric: %s)"
          % (plots_dir, results_dir, metric))


def main():
    ap = argparse.ArgumentParser(description="Benchmark redundancy_checker and compare machines.")
    ap.add_argument("--machine", help="Label of the current machine (e.g. rtx2060). Starts data collection.")
    ap.add_argument("--plots", action="store_true", help="Generate the plots from the CSV files in --results-dir.")
    ap.add_argument("--metric", choices=["auto", "kernel", "total", "domain"], default="auto",
                    help="Plot metric: kernel (large suite), total (small suite), domain (shuffle ablation), auto (default).")
    ap.add_argument("--binary", default=None, help="Path to the executable (default: auto-detect).")
    ap.add_argument("--benchmark-dir", default="benchmark/benchmark_small", help="Directory containing the system_*.txt files.")
    ap.add_argument("--results-dir", default="results/results_small", help="Directory for the result CSV files.")
    ap.add_argument("--plots-dir", default="plots/plots_small", help="Output directory for the plots.")
    ap.add_argument("--repeats", type=int, default=5, help="Repetitions per file (median is kept). Default 5.")
    ap.add_argument("--threads", type=int, default=None,
                    help="Number of OpenMP threads (sets OMP_NUM_THREADS for the executable). Only for ./redundancy_checker_omp.")
    args = ap.parse_args()

    if args.plots:
        make_plots(args.results_dir, args.plots_dir, args.metric)
    elif args.machine:
        binary = args.binary or find_binary()
        print("Machine: %s | Binary: %s | Input: %s" % (args.machine, binary, args.benchmark_dir))
        run_benchmarks(args.machine, binary, args.benchmark_dir, args.results_dir, args.repeats, args.threads)
    else:
        ap.error("specify --machine <label> to collect data, or --plots to generate the plots.")


if __name__ == "__main__":
    main()

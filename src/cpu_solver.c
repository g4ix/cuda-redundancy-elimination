/*
 * cpu_solver.c — Baseline CPU per il confronto con la versione CUDA.
 *
 * Implementa lo STESSO algoritmo del binario GPU (stessa semantica, stessi
 * criteri, stesso tie-break sulle disequazioni mutuamente implicate), in C puro,
 * senza alcuna dipendenza da CUDA:
 *
 *   Fase 1: Domain Redundancy  — O(N*R)
 *   Fase 2: Pairwise Inequality — O(N^2 * R)
 *
 * (La trasposizione non serve: su CPU l'accesso row-major ad A e' gia'
 *  cache-friendly.)
 *
 * Lo stesso sorgente produce DUE eseguibili, come per l'ablation shared/shfl:
 *   - senza flag        -> versione SEQUENZIALE  (make cpu)
 *   - con -fopenmp      -> versione MULTITHREAD  (make omp)
 * Le direttive OpenMP sono attive solo quando la macro _OPENMP e' definita dal
 * compilatore, cosi' le due versioni condividono esattamente lo stesso codice di
 * calcolo e l'unica variabile del confronto e' la parallelizzazione.
 *
 * L'output replica il formato del binario CUDA, cosi' benchmark.py e
 * validate_tests.py funzionano senza modifiche:
 *
 *   python benchmark.py --machine ryzen3600_cpu --binary ./redundancy_checker_cpu \
 *       --benchmark-dir benchmark/benchmark_large --results-dir results/results_large
 *
 * Compilazione:  make cpu   /   make omp
 */

#ifndef _WIN32
#define _POSIX_C_SOURCE 200112L   /* clock_gettime con -std=c99 */
#endif

#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* ---------- Timer monotono portabile (ms) ----------
 * Misuriamo tempo di parete (wall-clock): con piu' thread e' l'unica misura
 * sensata, perche' il tempo di CPU sommerebbe il lavoro di tutti i core.      */
#ifdef _WIN32
#include <windows.h>
static double now_ms(void) {
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER t;
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return 1000.0 * (double)t.QuadPart / (double)freq.QuadPart;
}
#else
#include <time.h>
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1.0e6;
}
#endif

/* ---------- Dati ---------- */
typedef struct {
    int N, R;
    float *A, *C, *L, *U;
    bool  *IsRedundant;
} System;

static void freeSystem(System *s) {
    free(s->A); free(s->C); free(s->L); free(s->U); free(s->IsRedundant);
}

static bool readInput(const char *filename, System *s) {
    FILE *f = fopen(filename, "r");
    if (!f) { fprintf(stderr, "Error: Unable to open input file: %s\n", filename); return false; }
    if (fscanf(f, "%d %d", &s->N, &s->R) != 2 || s->N <= 0 || s->R <= 0) {
        fprintf(stderr, "Error: Unable to read N and R from file %s.\n", filename);
        fclose(f); return false;
    }
    s->A = malloc((size_t)s->N * s->R * sizeof(float));
    s->C = malloc((size_t)s->N * sizeof(float));
    s->L = malloc((size_t)s->R * sizeof(float));
    s->U = malloc((size_t)s->R * sizeof(float));
    s->IsRedundant = calloc((size_t)s->N, sizeof(bool));
    if (!s->A || !s->C || !s->L || !s->U || !s->IsRedundant) {
        fprintf(stderr, "Error: host memory allocation failed.\n");
        fclose(f); freeSystem(s); return false;
    }
    for (int i = 0; i < s->N; ++i) {
        for (int j = 0; j < s->R; ++j)
            if (fscanf(f, "%f", &s->A[i * s->R + j]) != 1) {
                fprintf(stderr, "Error: Insufficient data for A in file %s.\n", filename);
                fclose(f); freeSystem(s); return false;
            }
        if (fscanf(f, "%f", &s->C[i]) != 1) {
            fprintf(stderr, "Error: Missing known term for inequality %d in file %s.\n", i, filename);
            fclose(f); freeSystem(s); return false;
        }
    }
    for (int j = 0; j < s->R; ++j)
        if (fscanf(f, "%f %f", &s->L[j], &s->U[j]) != 2) {
            fprintf(stderr, "Error: Insufficient data for domain constraints for variable x%d in file %s.\n", j, filename);
            fclose(f); freeSystem(s); return false;
        }
    fclose(f);
    return true;
}

/* ---------- Fase 1: Domain Redundancy (stessa semantica del kernel GPU) ----------
 * Ogni iterazione i e' indipendente e scrive solo IsRedundant[i]: nessuna corsa. */
static void domainRedundancy(const System *s) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < s->N; ++i) {
        float m = 0.0f;
        for (int k = 0; k < s->R; ++k) {
            float a = s->A[i * s->R + k];
            if (a > 0.0f)      m += a * s->L[k];
            else if (a < 0.0f) m += a * s->U[k];
        }
        if (m >= s->C[i]) s->IsRedundant[i] = true;
    }
}

/* ---------- Fase 2: Pairwise Inequality (stesso tie-break del kernel GPU) ----------
 * Parallelizziamo il ciclo esterno: le coppie (i,j) sono indipendenti, i dati in
 * lettura (A, C, L, U) sono condivisi e immutabili, e le uniche scritture sono
 * IsRedundant[j] = true. Piu' thread possono scrivere sulla stessa cella, ma
 * sempre lo stesso valore e senza mai rileggerla: e' la stessa "race benigna"
 * della versione CUDA, quindi il risultato e' deterministico e identico a quello
 * sequenziale, qualunque sia il numero di thread. */
static void pairwiseRedundancy(const System *s) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < s->N; ++i) {
        for (int j = 0; j < s->N; ++j) {
            if (i == j) continue;
            float M = 0.0f, M_rev = 0.0f;
            const float *Ai = &s->A[i * s->R];
            const float *Aj = &s->A[j * s->R];
            for (int k = 0; k < s->R; ++k) {
                float d = Aj[k] - Ai[k];
                if (d > 0.0f)      { M += d * s->L[k]; M_rev -= d * s->U[k]; }
                else if (d < 0.0f) { M += d * s->U[k]; M_rev -= d * s->L[k]; }
            }
            float Delta = s->C[j] - s->C[i];
            if (M >= Delta) {
                bool reverse_implies = (M_rev >= -Delta);
                if (!reverse_implies || j > i)
                    s->IsRedundant[j] = true;  /* stessa regola della versione CUDA */
            }
        }
    }
}

/* ---------- Stampa (stesso formato di utils.c per compatibilita' con gli script) ---------- */
static void printSystemRows(const System *s, bool onlySurvivors) {
    for (int i = 0; i < s->N; ++i) {
        if (onlySurvivors && s->IsRedundant[i]) continue;
        printf("[%d] ", i);
        for (int j = 0; j < s->R; ++j)
            printf("%+10.2f*x_%-2d ", s->A[i * s->R + j], j);
        printf(" >= %+10.2f\n", s->C[i]);
    }
    printf("\n");
}

int main(int argc, char *argv[]) {
    if (argc != 2) { fprintf(stderr, "USAGE: %s <input_file>\n", argv[0]); return 1; }

    System s = {0};
    if (!readInput(argv[1], &s)) {
        fprintf(stderr, "Failed to read input from %s\n", argv[1]);
        return 1;
    }

    printf("=== INPUT DATA ===\n");
    printf("Number of inequalities: %d\n", s.N);
    printf("Number of variables: %d\n\n", s.R);
    printSystemRows(&s, false);
    printf("Domain constraints:\n");
    for (int j = 0; j < s.R; ++j)
        printf("        L[%d] = %-10.2f <= x_%-2d <= %-10.2f = U[%d]\n", j, s.L[j], j, s.U[j], j);
    printf("\n");
#ifdef _OPENMP
    printf("Domain reduction: CPU OpenMP baseline (%d threads)\n\n", omp_get_max_threads());
#else
    printf("Domain reduction: CPU sequential baseline (single thread)\n\n");
#endif

    /* ===== Misura: solo il calcolo, esclusi I/O e allocazioni (come i kernel GPU) ===== */
    double t0 = now_ms();
    domainRedundancy(&s);
    double t1 = now_ms();
    pairwiseRedundancy(&s);
    double t2 = now_ms();

    double domain_ms = t1 - t0;
    double kernel_ms = t2 - t0;   /* domain + pairwise: equivalente del "tempo kernel" GPU */

    /* Footprint dei dati, stessa convenzione analitica del binario GPU */
    size_t mem = (size_t)s.N * s.R * sizeof(float)
               + (size_t)s.N * sizeof(float)
               + (size_t)s.R * sizeof(float) * 2
               + (size_t)s.N * sizeof(bool);

    printf("=== FINAL NON-REDUNDANT SYSTEM ===\n\n");
    printSystemRows(&s, true);
    printf("=== SUMMARY ===\n\n");

    int redundant_count = 0;
    printf("Redundant inequalities indices: ");
    bool first = true;
    for (int i = 0; i < s.N; ++i)
        if (s.IsRedundant[i]) {
            if (!first) printf(", ");
            printf("%d", i);
            first = false;
            redundant_count++;
        }
    if (redundant_count == 0) printf("None");
    printf("\n\n");

    printf("Total redundant inequalities: %d / %d\n", redundant_count, s.N);
    printf("Domain kernel time (ms): %.3f\n", domain_ms);
    printf("Kernel time (ms): %.3f\n", kernel_ms);
    printf("Total elapsed time (CPU computation): %.3f ms\n", kernel_ms);
    printf("CPU memory usage: %zu B (%d MB)\n", mem, (int)(mem / (1024 * 1024)));

    freeSystem(&s);
    return 0;
}

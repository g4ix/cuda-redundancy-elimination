#!/bin/bash
# Prepara la cartella di consegna e il relativo archivio zip.
#
# Raccoglie in consegna/ProgettoPsAP/ soltanto i file che vanno consegnati:
# sorgenti, Makefile, script, casi di test, dataset, risultati grezzi, grafici
# e la relazione in formato PDF. Restano fuori i sorgenti LaTeX, i binari
# compilati, gli oggetti, la cartella .git e i materiali di lavoro interni.
#
# Utilizzo:  ./prepara_consegna.sh     (dalla radice del progetto)

set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
NOME="ProgettoPsAP_Fontanot_Simeoni"
DEST="$ROOT/consegna/$NOME"

# --- La relazione deve essere gia' compilata -------------------------------
if [ ! -f "$ROOT/relazione/main.pdf" ]; then
    echo "ERRORE: relazione/main.pdf non trovato."
    echo "Compila prima la relazione:  cd relazione && latexmk -pdf main.tex"
    exit 1
fi

echo "Preparazione di consegna/$NOME ..."
rm -rf "$ROOT/consegna"
mkdir -p "$DEST/src"

# --- Relazione: solo il PDF ------------------------------------------------
cp "$ROOT/relazione/main.pdf" "$DEST/Relazione.pdf"

# --- Sorgenti --------------------------------------------------------------
cp "$ROOT/src/cuda_solver.cu" "$DEST/src/"
cp "$ROOT/src/utils.c"        "$DEST/src/"
cp "$ROOT/src/utils.h"        "$DEST/src/"
cp "$ROOT/src/cpu_solver.c"   "$DEST/src/"

# --- Build e documentazione ------------------------------------------------
cp "$ROOT/Makefile"  "$DEST/"
cp "$ROOT/README.md" "$DEST/"

# --- Script di test, generazione dataset e benchmark ----------------------
cp "$ROOT/validate_tests.py"    "$DEST/"
cp "$ROOT/system_generator.py"  "$DEST/"
cp "$ROOT/benchmark.py"         "$DEST/"
cp "$ROOT/compare_cpu_gpu.py"   "$DEST/"
cp "$ROOT/run_tests.sh"         "$DEST/"
cp "$ROOT/run_tests.bat"        "$DEST/"

# --- Casi di test, dataset, risultati grezzi e grafici -------------------
cp -r "$ROOT/test"      "$DEST/"
cp -r "$ROOT/benchmark" "$DEST/"
cp -r "$ROOT/results"   "$DEST/"
cp -r "$ROOT/plots"     "$DEST/"

# --- Rimozione di eventuali artefatti finiti nelle copie ------------------
find "$DEST" -name "__pycache__" -type d -prune -exec rm -rf {} + 2>/dev/null || true
find "$DEST" -name "*.pyc" -delete 2>/dev/null || true
find "$DEST" -name "*.o"   -delete 2>/dev/null || true

# --- Archivio zip ----------------------------------------------------------
cd "$ROOT/consegna"
if command -v zip >/dev/null 2>&1; then
    zip -rq "$NOME.zip" "$NOME"
else
    # Fallback senza il pacchetto zip: usa la libreria standard di Python
    python3 -c "import shutil; shutil.make_archive('$NOME', 'zip', '.', '$NOME')"
fi

echo ""
echo "Fatto."
echo "  Cartella: consegna/$NOME/"
echo "  Archivio: consegna/$NOME.zip  ($(du -h "$NOME.zip" | cut -f1))"
echo ""
echo "Contenuto:"
find "$NOME" -maxdepth 1 -mindepth 1 | sed 's|^|  |' | sort

#!/usr/bin/env bash
# Controlli sui tre fit LEMON, in fila (non rifittano nulla).
#
#   bash scripts/run_analisi.sh       tutto
#   bash scripts/run_analisi.sh 3     riparte dal passo 3
#
# Passi: 1 formula contro simulazione, 2 figure, 3 quadro per banda, 4 origine dell'alfa.
# Se un passo fallisce si passa al successivo; il dettaglio e' in results/log/avvisi.log.

cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1

DA=1
for a in "$@"; do
    case "$a" in
        [1-4]) DA=$a ;;
        *) echo "argomento sconosciuto: $a"; exit 1 ;;
    esac
done

trap 'echo; echo "Interrotto."; exit 130' INT

RUN=(lemon_wc_E_wc_slow lemon_wc_E_wc_fast lemon_jr)
PY=(conda run -n wholebrain --no-capture-output python -u)

ESITI=()
passo() {
    local n=$1 nome=$2
    shift 2
    (( n < DA )) && return
    echo
    echo "=== Passo $n di 4: $nome  ($(date +%H:%M)) ==="
    if "${PY[@]}" "$@"; then
        ESITI+=("$n  ok       $nome")
    else
        ESITI+=("$n  FALLITO  $nome")
    fi
}

passo 1 "formula contro simulazione"  scripts/10_formula_vs_simulation.py "${RUN[@]}" --workers 3
passo 2 "figure"                      scripts/07_make_figures.py "${RUN[@]}"
passo 3 "quadro per banda"            scripts/11_full_picture.py "${RUN[@]}"
for r in "${RUN[@]}"; do
    passo 4 "origine dell'alfa, $r"   scripts/09_alpha_origin.py "$r"
done

echo
echo "=== Fine  ($(date +%H:%M)) ==="
printf '%s\n' "${ESITI[@]}"

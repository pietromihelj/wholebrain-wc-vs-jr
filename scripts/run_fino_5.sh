#!/usr/bin/env bash
# Passi 1-5 in fila: recupero WC lento/veloce, poi fit su LEMON (WC lento, WC veloce, JR).
#
#   bash scripts/run_fino_5.sh          meta' processore (si puo' giocare)
#   bash scripts/run_fino_5.sh notte    tutto il processore
#   bash scripts/run_fino_5.sh 3        riparte dal passo 3   (anche: notte 3)
#
# Se un passo fallisce si passa al successivo; il dettaglio e' in results/log/avvisi.log.

cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1

CPU=(taskset -c 6-11,18-23)
W=12
DA=1
for a in "$@"; do
    case "$a" in
        notte) CPU=(); W=-1 ;;
        [1-5]) DA=$a ;;
        *) echo "argomento sconosciuto: $a"; exit 1 ;;
    esac
done

trap 'echo; echo "Interrotto."; exit 130' INT

ESITI=()
passo() {
    local n=$1 nome=$2
    shift 2
    (( n < DA )) && return
    echo
    echo "=== Passo $n di 5: $nome  ($(date +%H:%M)) ==="
    if "${CPU[@]}" conda run -n wholebrain --no-capture-output python -u "$@" --workers "$W"; then
        ESITI+=("$n  ok       $nome")
    else
        ESITI+=("$n  FALLITO  $nome")
    fi
}

FIT=(scripts/06_fit_baseline.py --source lemon --skip-nulls)

passo 1 "recupero WC lento"    scripts/08_recovery.py --model wc --variant wc_slow --cross
passo 2 "recupero WC veloce"   scripts/08_recovery.py --model wc --variant wc_fast --cross
passo 3 "fit LEMON WC lento"   "${FIT[@]}" --model wc --variant wc_slow
passo 4 "fit LEMON WC veloce"  "${FIT[@]}" --model wc --variant wc_fast
passo 5 "fit LEMON JR"         "${FIT[@]}" --model jr

echo
echo "=== Fine  ($(date +%H:%M)) ==="
printf '%s\n' "${ESITI[@]}"

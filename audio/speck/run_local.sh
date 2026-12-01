#!/bin/bash
# Every line of the run lists on this machine, P at a time (default 4, 3 threads each); same outputs as run_array.sbatch.
#   DATA=<cohort>/pipeline ROOT=<runs dir> LISTS=<run list(s)> bash audio/speck/run_local.sh    (from the repo root)
# (audio/speck/final20_speck.sh calls it for the final Speck SNNs.)
source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}/../../snnbci_env.sh"   # paths.yaml -> $SNNBCI_*
set -eo pipefail
DATA="${DATA:?set DATA to a cohort pipeline folder}"
ROOT="${ROOT:?set ROOT to the runs folder}"; P="${P:-4}"; export OMP_NUM_THREADS="${THREADS:-3}"
mkdir -p "$ROOT"
one() {
    NAME=$(echo "$1" | cut -d'|' -f1 | xargs); CFG=$(echo "$1" | cut -d'|' -f2 | xargs); SETS=$(echo "$1" | cut -d'|' -f3)
    OUT="$ROOT/$NAME"; mkdir -p "$OUT"
    [ -f "$OUT/done" ] && { echo "[skip] $NAME"; return 0; }
    echo "[start] $NAME $(date +%H:%M)"
    # shellcheck disable=SC2086
    python3 -m snndec.train "snndec/configs/$CFG.yaml" --data "$DATA" --out "$OUT" --device cpu \
        --set data.features=features_counts_daynorm.npy $SETS > "$OUT/train.log" 2>&1 && touch "$OUT/done"
    echo "[done] $NAME $(date +%H:%M): $(grep -c '^epoch' "$OUT/train.log") epochs, best $(grep -o 'r_valid [0-9.]*' "$OUT/train.log" | sort -k2 -n | tail -1)"
}
export -f one; export DATA ROOT
cat ${LISTS:?set LISTS to one or more run lists} | grep -v '^[[:space:]]*\(#\|$\)' \
    | tr '\n' '\0' | xargs -0 -P "$P" -n 1 bash -c 'one "$1"' _

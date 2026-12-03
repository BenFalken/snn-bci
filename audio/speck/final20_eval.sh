#!/bin/bash
# FINAL 20-word audio set, step 3 of 3, ON THE MAC, from the repository root: fetch the LSNNs from Oscar, stream each
# over the whole recording (snndec.evaluate), then word ID / band r on validation and test (figures/
# collect_audio_intelligibility.py), which compares the two LSNN arms (F20S, F20RS) per monkey.
#   networks   $SNNBCI_SNN_RUNS/audio_${TAG}_<M>/<run>/            (best.pt, train.log, done)
#   outputs    $SNNBCI_WORKSPACE/final_results/audio_${TAG}/<M>_<run>/preds/{valid,test}.npy
#   FETCH_ONLY=1 bash audio/speck/final20_eval.sh     only the copy (run it in your own Terminal, for Duo)
#   FETCH=0 bash audio/speck/final20_eval.sh          score what has been fetched
# PARTIAL=1 also scores runs still training (best.pt so far; marked 'partial', and scored again once they finish).
# Choose the arm on VALIDATION word ID (both monkeys); then set collect_final.AUDIO_LSNN_RUN.
source "$(cd "$(dirname "$0")" && pwd)/../../snnbci_env.sh"
set -o pipefail
SD=$(cd "$(dirname "$0")/../.." && pwd); cd "$SD"
REMOTE="$SNNBCI_OSCAR_USER@ssh.ccv.brown.edu"
COH=${COH:-$([ "${TAG:-final20}" = five ] && echo FIVEWORD_DAYNORM || echo ALLWORDS_VOCAB20_DAYNORM)}; TAG=${TAG:-final20}   # TAG=five COH=FIVEWORD_DAYNORM: the five-word task
OUT=$SNNBCI_WORKSPACE/final_results/audio_${TAG}; mkdir -p "$OUT"
LIST=audio/speck/runs_final20_lsnn.txt
if [ "${FETCH:-1}" = 1 ]; then
  for m in ${MONKEYS:-Neil Gomez}; do
    rsync -av --include='*/' --include='best.pt' --include='train.log' --include='done' --exclude='*' \
        "$REMOTE:$SNNBCI_OSCAR_HOME/scratch/audio_${TAG}_$m/" "$SNNBCI_SNN_RUNS/audio_${TAG}_$m/"
  done
fi
[ "${FETCH_ONLY:-0}" = 1 ] && { echo "fetched; score with: FETCH=0 bash $0"; exit 0; }
export OMP_NUM_THREADS=3
for m in ${MONKEYS:-Neil Gomez}; do
  for r in $(grep -v '^[[:space:]]*\(#\|$\)' $LIST | cut -d'|' -f1 | xargs); do
    R=$SNNBCI_SNN_RUNS/audio_${TAG}_$m/$r; N=$OUT/${m}_$r; mkdir -p "$N"
    [ -f "$N/partial" ] && [ -f "$R/done" ] && { rm -rf "$N/partial" "$N/eval.txt" "$N/preds"; echo "[rescore] $m $r"; }
    [ -s "$N/eval.txt" ] && continue
    if [ -f "$R/done" ]; then :
    elif [ "${PARTIAL:-0}" = 1 ] && [ -f "$R/best.pt" ]; then touch "$N/partial"; echo "[partial] $m $r"
    else echo "[not finished] $m $r"; continue; fi
    python3 -W ignore -m snndec.evaluate audio "$R/best.pt" --data "$SNNBCI_AUDITORY_DATA/$m/aSTG/$COH/pipeline" \
        --save-predictions "$N/preds" > "$N/eval.txt" 2>&1 && echo "[scored] $m $r"
  done
done
[ "$TAG" = final20 ] && (cd figures && python3 -W ignore collect_audio_intelligibility.py --split valid --jobs 8)
echo "FINAL20 LSNN EVAL DONE $(date +%H:%M): choose the arm on the per-monkey validation table above"

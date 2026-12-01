#!/bin/bash
# EXPLORATORY round W (runs_intel.txt), step 3 of 3, ON THE MAC, from the repository root: fetch the trained networks
# from Oscar, score the LSNNs streaming (as LS1) and calibrate the Speck SNNs exactly as FS3 was (label-free layer-1
# sweep on validation, then the readout refit), then word ID / band r / smoothness on validation and test.
#   networks     $SNNBCI_SNN_RUNS/audio_intel_<M>/<run>/
#   outputs      $SNNBCI_WORKSPACE/final_results/audio_intel/<M>_<run>/   (read by figures/collect_audio_intelligibility.py)
# Nothing of LS1, FS3 or the final results is touched. FETCH=0 skips the copy. PARTIAL=1 also scores runs that have a
# best.pt but no 'done' marker (Slurm's 24 h limit cut training short; best.pt is the best validation epoch so far):
# each such run gets a 'partial' file in its output folder, and is scored again once it has finished.
# FETCH_ONLY=1 only copies the networks (run that part in your own Terminal for Duo; then FETCH=0 to score).
source "$(cd "$(dirname "$0")" && pwd)/../../../snnbci_env.sh"
set -o pipefail
SD=$(cd "$(dirname "$0")/../../.." && pwd); cd "$SD"
REMOTE="$SNNBCI_OSCAR_USER@ssh.ccv.brown.edu"
OUT=$SNNBCI_WORKSPACE/final_results/audio_intel; mkdir -p "$OUT"
LIST=${RUNS_LIST:-audio/speck/rounds/runs_intel.txt}       # round X: RUNS_LIST=audio/speck/rounds/runs_intel2.txt
for m in ${MONKEYS:-Neil Gomez}; do
  [ "${FETCH:-1}" = 1 ] && rsync -av --include='*/' --include='best.pt' --include='train.log' --include='done' --exclude='*' \
      "$REMOTE:$SNNBCI_OSCAR_HOME/scratch/audio_intel_$m/" "$SNNBCI_SNN_RUNS/audio_intel_$m/"
done
[ "${FETCH_ONLY:-0}" = 1 ] && { echo "fetched; score with FETCH=0 PARTIAL=1 RUNS_LIST=$LIST bash $0"; exit 0; }
export OMP_NUM_THREADS=3
usable() {   # $1 run folder, $2 output folder
  # scored while still training, finished since: drop the stale scores so the final checkpoint is scored
  [ -f "$2/partial" ] && [ -f "$1/done" ] && { rm -rf "$2/partial" "$2/eval.txt" "$2/preds" "$2/sweep.json" "$2/refit"; echo "[rescore] $1"; }
  [ -f "$1/done" ] && return 0
  [ "${PARTIAL:-0}" = 1 ] && [ -f "$1/best.pt" ] && { touch "$2/partial"; echo "[partial] $1"; return 0; }
  return 1
}
cal() {
  m=$1; r=$2; P=$SNNBCI_AUDITORY_DATA/$m/aSTG/ALLWORDS_NOVEL_DAYNORM/pipeline; C=$SNNBCI_SNN_RUNS/audio_intel_$m/$r/best.pt
  N=$OUT/${m}_$r; mkdir -p "$N"
  [ -f "$N/refit/refit.json" ] && { echo "[skip] $m $r"; return 0; }
  usable "$SNNBCI_SNN_RUNS/audio_intel_$m/$r" "$N" || { echo "[not finished] $m $r"; return 0; }
  python3 -W ignore chip/audio_l1_sweep.py "$P" "$C" --scales 1 1.5 2 3 4 6 --out "$N/sweep.json" > "$N/sweep.log" 2>&1
  k=$(python3 -c "import json; print(json.load(open('$N/sweep.json'))['chosen_scale'])")
  echo "[sweep] $m $r chose x$k $(date +%H:%M)"
  python3 -W ignore chip/audio_refit.py --pipeline "$P" --ckpt "$C" --scale "$k" --out "$N/refit" > "$N/refit.log" 2>&1
  echo "[refit] $m $r done $(date +%H:%M)"
}
export -f cal usable; export PARTIAL OUT SNNBCI_SNN_RUNS SNNBCI_AUDITORY_DATA
runs() { grep -v '^[[:space:]]*\(#\|$\)' $LIST | cut -d'|' -f1 | xargs -n1 | grep -E "$1"; }
for m in ${MONKEYS:-Neil Gomez}; do runs '^WS' | xargs -n1 echo "$m"; done | xargs -P 3 -L 1 bash -c 'cal $0 $1'
for m in ${MONKEYS:-Neil Gomez}; do                           # the LSNNs, scored streaming over the whole recording
  for r in $(runs '^WL'); do
    C=$SNNBCI_SNN_RUNS/audio_intel_$m/$r/best.pt; N=$OUT/${m}_$r; mkdir -p "$N"
    usable "$SNNBCI_SNN_RUNS/audio_intel_$m/$r" "$N" && [ ! -s "$N/eval.txt" ] && python3 -W ignore -m snndec.evaluate audio "$C" \
        --data "$SNNBCI_AUDITORY_DATA/$m/aSTG/ALLWORDS_NOVEL_DAYNORM/pipeline" --save-predictions "$N/preds" > "$N/eval.txt" 2>&1
  done
done
(cd figures && python3 -W ignore collect_audio_intelligibility.py --split valid --jobs 8 \
    && python3 -W ignore collect_audio_intelligibility.py --split test --jobs 8)
echo "ROUND W EVAL DONE $(date +%H:%M)"

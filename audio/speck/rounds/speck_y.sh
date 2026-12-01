#!/bin/bash
# EXPLORATORY Speck round Y (runs_intel3.txt), ON THE MAC, from the repository root: train, calibrate exactly as FS3
# (label-free layer-1 sweep on validation with FS3's scales, then the readout refit), then word ID / band r / smoothness
# on validation and test (figures/collect_audio_intelligibility.py picks the runs up as speck_<run> lanes).
#   networks     $SNNBCI_SNN_RUNS/audio_intel_<M>/<run>/
#   outputs      $SNNBCI_WORKSPACE/final_results/audio_intel/<M>_<run>/
# Nothing of FS3 or the final results is touched. Restartable: finished runs and calibrations are skipped.
#   nohup bash audio/speck/rounds/speck_y.sh > $SNNBCI_SNN_RUNS/audio_speck_y.log 2>&1 &      (P=3 runs per monkey, THREADS=2 each)
source "$(cd "$(dirname "$0")" && pwd)/../../../snnbci_env.sh"
set -o pipefail
SD=$(cd "$(dirname "$0")/../../.." && pwd); cd "$SD"
AD=$SNNBCI_AUDITORY_DATA
OUT=$SNNBCI_WORKSPACE/final_results/audio_intel; mkdir -p "$OUT"
LIST=audio/speck/rounds/runs_intel3.txt
for m in ${MONKEYS:-Neil Gomez}; do                     # both monkeys at once, P runs each
  ( echo "[train start] $m $(date +%H:%M)"
    DATA=$AD/$m/aSTG/ALLWORDS_NOVEL_DAYNORM/pipeline ROOT=$SNNBCI_SNN_RUNS/audio_intel_$m P=${P:-3} THREADS=${THREADS:-2} \
        LISTS=$LIST bash audio/speck/run_local.sh
    echo "[train done] $m $(date +%H:%M)" ) &
done
wait
export OMP_NUM_THREADS=3
cal() {
  m=$1; r=$2; P=$AD/$m/aSTG/ALLWORDS_NOVEL_DAYNORM/pipeline; C=$SNNBCI_SNN_RUNS/audio_intel_$m/$r/best.pt
  N=$OUT/${m}_$r; mkdir -p "$N"
  [ -f "$N/refit/refit.json" ] && { echo "[skip] $m $r"; return 0; }
  [ -f "$SNNBCI_SNN_RUNS/audio_intel_$m/$r/done" ] || { echo "[not finished] $m $r"; return 0; }
  python3 -W ignore chip/audio_l1_sweep.py "$P" "$C" --scales 0.75 1 1.5 2 3 4 6 --out "$N/sweep.json" > "$N/sweep.log" 2>&1
  k=$(python3 -c "import json; print(json.load(open('$N/sweep.json'))['chosen_scale'])")
  echo "[sweep] $m $r chose x$k $(date +%H:%M)"
  python3 -W ignore chip/audio_refit.py --pipeline "$P" --ckpt "$C" --scale "$k" --out "$N/refit" > "$N/refit.log" 2>&1
  echo "[refit] $m $r done $(date +%H:%M)"
}
export -f cal; export AD OUT SNNBCI_SNN_RUNS
for m in ${MONKEYS:-Neil Gomez}; do grep -v '^[[:space:]]*\(#\|$\)' $LIST | cut -d'|' -f1 | xargs -n1 echo "$m"; done \
    | xargs -P 3 -L 1 bash -c 'cal $0 $1'
(cd figures && python3 -W ignore collect_audio_intelligibility.py --split valid --jobs 8 \
    && python3 -W ignore collect_audio_intelligibility.py --split test --jobs 8)
echo "SPECK ROUND Y DONE $(date +%H:%M)"

#!/bin/bash
# FINAL 20-word audio set (2026-12-01), ON THE MAC, from the repository root: the Speck SNN (runs_final20_speck.txt,
# exactly FS3) on ALLWORDS_VOCAB20_DAYNORM, both monkeys, then calibration exactly as FS3 (label-free layer-1 sweep on
# validation over x0.75-6, then the readout refit). Writes only new folders:
#   networks     $SNNBCI_SNN_RUNS/audio_${TAG}_<M>/<run>/
#   calibration  $SNNBCI_WORKSPACE/final_results/audio_${TAG}/<M>_<run>/
#   bash audio/speck/final20_speck.sh > $SNNBCI_SNN_RUNS/audio_speck_final20.log 2>&1
# The devkit chip run follows on the calibrated networks.
source "$(cd "$(dirname "$0")" && pwd)/../../snnbci_env.sh"
set -o pipefail
SD=$(cd "$(dirname "$0")/../.." && pwd); cd "$SD"
AD=$SNNBCI_AUDITORY_DATA; COH=${COH:-$([ "${TAG:-final20}" = five ] && echo FIVEWORD_DAYNORM || echo ALLWORDS_VOCAB20_DAYNORM)}; TAG=${TAG:-final20}   # TAG=five COH=FIVEWORD_DAYNORM: the five-word task
OUT=$SNNBCI_WORKSPACE/final_results/audio_${TAG}; mkdir -p "$OUT"
LIST=audio/speck/runs_final20_speck.txt
for m in ${MONKEYS:-Neil Gomez}; do
  echo "[train start] $m $(date +%H:%M)"
  DATA=$AD/$m/aSTG/$COH/pipeline ROOT=$SNNBCI_SNN_RUNS/audio_${TAG}_$m P=${P:-3} THREADS=${THREADS:-2} \
      LISTS=$LIST bash audio/speck/run_local.sh
  echo "[train done] $m $(date +%H:%M)"
done
export OMP_NUM_THREADS=3
cal() {
  m=$1; r=$2; P=$AD/$m/aSTG/$COH/pipeline; C=$SNNBCI_SNN_RUNS/audio_${TAG}_$m/$r/best.pt
  N=$OUT/${m}_$r; mkdir -p "$N"
  [ -f "$N/refit/refit.json" ] && { echo "[skip] $m $r"; return 0; }
  [ -f "$C" ] || { echo "[missing] $C"; return 0; }
  python3 -W ignore chip/audio_l1_sweep.py "$P" "$C" --scales 0.75 1 1.5 2 3 4 6 --out "$N/sweep.json" > "$N/sweep.log" 2>&1
  k=$(python3 -c "import json; print(json.load(open('$N/sweep.json'))['chosen_scale'])")
  echo "[sweep] $m $r chose x$k $(date +%H:%M)"
  python3 -W ignore chip/audio_refit.py --pipeline "$P" --ckpt "$C" --scale "$k" --out "$N/refit" > "$N/refit.log" 2>&1
  echo "[refit] $m $r done $(date +%H:%M)"
}
export -f cal; export OUT SNNBCI_SNN_RUNS AD COH TAG
for m in ${MONKEYS:-Neil Gomez}; do
  grep -v '^[[:space:]]*\(#\|$\)' $LIST | cut -d'|' -f1 | xargs -n1 | xargs -n1 echo "$m"
done | xargs -P 3 -L 1 bash -c 'cal $0 $1'
echo "SPECK FINAL20 DONE $(date +%H:%M)"

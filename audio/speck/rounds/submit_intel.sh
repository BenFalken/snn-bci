#!/bin/bash
# EXPLORATORY round W (runs_intel.txt), step 2 of 3, ON OSCAR, from the repository root: one CPU array per monkey
# (15 runs each: WL1, WL3, WLT, WLA, WS3 x 3 seeds) with run_array.sbatch. Networks go to
# $SNNBCI_OSCAR_HOME/scratch/audio_intel_<M>/<run>/ (best.pt, train.log, done); nothing else is touched.
#   bash audio/speck/rounds/submit_intel.sh            (ARRAY=0-14 by default; MONKEYS="Neil Gomez")
# Settings: RUNS_LIST (default runs_intel.txt; round X: audio/speck/rounds/runs_intel2.txt), ARRAY, MONKEYS, CPUS (2), TIME (24:00:00).
# Round X (2026-11-30):
#   RUNS_LIST=audio/speck/rounds/runs_intel2.txt ARRAY=0,2,3,5,7,8,10,12,13 TIME=36:00:00 bash audio/speck/rounds/submit_intel.sh
#   RUNS_LIST=audio/speck/rounds/runs_intel2.txt ARRAY=1,4,6,9,11,14 CPUS=8 TIME=72:00:00 bash audio/speck/rounds/submit_intel.sh
source "$(cd "$(dirname "$0")" && pwd)/../../../snnbci_env.sh"
set -eo pipefail
mkdir -p audio/speck/logs
L=${RUNS_LIST:-audio/speck/rounds/runs_intel.txt}
N=$(grep -cv '^[[:space:]]*\(#\|$\)' $L)
for m in ${MONKEYS:-Neil Gomez}; do
  D=$SNNBCI_OSCAR_HOME/scratch/audio_intel_data/$m
  for f in window_features_train window_features_valid window_features_test window_targets_train window_targets_valid \
      window_targets_test features features_counts_daynorm features_scaled_full features_4ms_counts features_4ms_counts_daynorm; do
    [ -f "$D/$f.npy" ] || { echo "$m: $D/$f.npy missing (upload incomplete): rerun intel_upload.sh on the Mac"; exit 1; }
  done
  sbatch -J AUDIO_INTEL_${m:0:1} --time="${TIME:-24:00:00}" -c "${CPUS:-2}" --export=ALL,RUNS=$L,ROOT=$SNNBCI_OSCAR_HOME/scratch/audio_intel_$m,DATA=$D \
      --array="${ARRAY:-0-$((N - 1))}" audio/speck/run_array.sbatch
done

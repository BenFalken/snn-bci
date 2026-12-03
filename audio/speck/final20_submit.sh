#!/bin/bash
# FINAL 20-word audio set (2026-12-01), step 2 of 3, ON OSCAR, from the repository root: the audio LSNN
# (runs_final20_lsnn.txt: F20S array 0-2, F20RS array 3-5), one CPU array per monkey with run_array.sbatch.
# Networks go to $SNNBCI_OSCAR_HOME/scratch/audio_${TAG}_<M>/<run>/ (best.pt, train.log, done).
#   TAG=final20 ARRAY=0-5 bash audio/speck/final20_submit.sh   (both arms; TAG and, for final20, ARRAY are required)
#   TAG=five COH=FIVEWORD_DAYNORM ARRAY=0-2 bash audio/speck/final20_submit.sh   (the five-word task, F20S)
# Stopping on the full objective trains longer than WLT (WLXS: 60+ epochs), hence 72 h by default.
# Settings: ARRAY (0-5), MONKEYS ("Neil Gomez"), CPUS (2), TIME (72:00:00).
source "$(cd "$(dirname "$0")" && pwd)/../../snnbci_env.sh"
set -eo pipefail
[ -n "$TAG" ] || { echo "set TAG explicitly: TAG=final20 (the final 20-word runs, already trained) or TAG=five COH=FIVEWORD_DAYNORM"; exit 1; }
[ "$TAG" = final20 ] && [ -z "$ARRAY" ] && { echo "TAG=final20 resubmits the FINAL runs: also set ARRAY (e.g. ARRAY=2 MONKEYS=Neil)"; exit 1; }
COH=${COH:-$([ "${TAG:-final20}" = five ] && echo FIVEWORD_DAYNORM || echo ALLWORDS_VOCAB20_DAYNORM)}   # TAG=five COH=FIVEWORD_DAYNORM: the reference study's five-word task
J=AUDIO_F20; [ "$TAG" = final20 ] || J=AUDIO_$(echo "$TAG" | tr a-z A-Z)   # job names: AUDIO_F20_N (oscar_check.sh), AUDIO_FIVE_N
mkdir -p audio/speck/logs
L=audio/speck/runs_final20_lsnn.txt
N=$(grep -cv '^[[:space:]]*\(#\|$\)' $L)
for m in ${MONKEYS:-Neil Gomez}; do
  D=$SNNBCI_OSCAR_HOME/scratch/audio_${TAG}_data/$m
  for f in window_features_train window_features_valid window_features_test window_targets_train window_targets_valid \
      window_targets_test features features_counts_daynorm features_scaled_full features_4ms_counts features_4ms_counts_daynorm; do
    [ -f "$D/$f.npy" ] || { echo "$m: $D/$f.npy missing (upload incomplete): rerun final20_upload.sh on the Mac"; exit 1; }
  done
  sbatch -J "$J"_${m:0:1} --time="${TIME:-72:00:00}" -c "${CPUS:-2}" \
      --export=ALL,RUNS=$L,ROOT=$SNNBCI_OSCAR_HOME/scratch/audio_${TAG}_$m,DATA=$D \
      --array="${ARRAY:-0-$((N - 1))}" audio/speck/run_array.sbatch
done

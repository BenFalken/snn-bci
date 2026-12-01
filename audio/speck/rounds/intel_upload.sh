#!/bin/bash
# EXPLORATORY round W (runs_intel.txt), step 1 of 3, ON THE MAC: copy the two audio cohorts' training inputs to Oscar
# (only the files snndec.train reads; ~0.9 GB Gomez, ~1.2 GB Neil) into $SNNBCI_OSCAR_HOME/scratch/audio_intel_data/<M>/.
#   bash audio/speck/rounds/intel_upload.sh
# Step 2 (Oscar): bash audio/speck/rounds/submit_intel.sh. Step 3 (Mac): bash audio/speck/rounds/intel_eval.sh.
source "$(cd "$(dirname "$0")" && pwd)/../../../snnbci_env.sh"
set -eo pipefail
REMOTE="$SNNBCI_OSCAR_USER@ssh.ccv.brown.edu"
FILES="window_features_train.npy window_features_valid.npy window_features_test.npy window_targets_train.npy
window_targets_valid.npy window_targets_test.npy features.npy features_counts_daynorm.npy features_scaled_full.npy
features_4ms_counts.npy features_4ms_counts_daynorm.npy"
for m in ${MONKEYS:-Neil Gomez}; do
  P="$SNNBCI_AUDITORY_DATA/$m/aSTG/ALLWORDS_NOVEL_DAYNORM/pipeline"
  for f in $FILES; do [ -f "$P/$f" ] || { echo "missing $P/$f"; exit 1; }; done
  # shellcheck disable=SC2086
  (cd "$P" && rsync -av --progress --rsync-path="mkdir -p $SNNBCI_OSCAR_HOME/scratch/audio_intel_data/$m && rsync" \
      $FILES "$REMOTE:$SNNBCI_OSCAR_HOME/scratch/audio_intel_data/$m/")
done
echo "uploaded; on Oscar: cd ~/snn-bci && git pull && bash audio/speck/rounds/submit_intel.sh"

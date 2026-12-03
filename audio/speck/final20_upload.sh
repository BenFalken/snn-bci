#!/bin/bash
# FINAL 20-word audio set (2026-12-01), step 1 of 3, ON THE MAC (your own Terminal, for Duo): copy the 20-word cohort's
# training inputs (ALLWORDS_VOCAB20_DAYNORM, only the files snndec.train reads) to
# $SNNBCI_OSCAR_HOME/scratch/audio_${TAG}_data/<M>/. Needs the reference pipeline's window files, i.e. the Docker run
# (run_auditory_experiment.py --date ALLWORDS_VOCAB20_DAYNORM) must have passed its preprocessing stage.
#   bash audio/speck/final20_upload.sh
# Step 2 (Oscar): bash audio/speck/final20_submit.sh. Step 3 (Mac): FETCH + score (prepared once the recipe is chosen).
source "$(cd "$(dirname "$0")" && pwd)/../../snnbci_env.sh"
set -eo pipefail
TAG=${TAG:-final20}; COH=${COH:-$([ "${TAG:-final20}" = five ] && echo FIVEWORD_DAYNORM || echo ALLWORDS_VOCAB20_DAYNORM)}   # TAG=five COH=FIVEWORD_DAYNORM: the reference study's five-word task
REMOTE="$SNNBCI_OSCAR_USER@ssh.ccv.brown.edu"
FILES="window_features_train.npy window_features_valid.npy window_features_test.npy window_targets_train.npy
window_targets_valid.npy window_targets_test.npy features.npy features_counts_daynorm.npy features_scaled_full.npy
features_4ms_counts.npy features_4ms_counts_daynorm.npy"
for m in ${MONKEYS:-Neil Gomez}; do
  P="$SNNBCI_AUDITORY_DATA/$m/aSTG/$COH/pipeline"
  for f in $FILES; do [ -f "$P/$f" ] || { echo "missing $P/$f (has the reference pipeline run on this cohort?)"; exit 1; }; done
  # shellcheck disable=SC2086
  (cd "$P" && rsync -av --progress --rsync-path="mkdir -p $SNNBCI_OSCAR_HOME/scratch/audio_${TAG}_data/$m && rsync" \
      $FILES "$REMOTE:$SNNBCI_OSCAR_HOME/scratch/audio_${TAG}_data/$m/")
done
echo "uploaded; on Oscar: cd ~/snn-bci && git pull && bash audio/speck/final20_submit.sh"

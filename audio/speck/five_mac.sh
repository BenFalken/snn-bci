#!/bin/bash
# The reference study's own five-word task (tree, good, north, cricket, program; Supplementary Note 10), ON THE MAC,
# from the repository root, after audio/build_word_dataset_daynorm.py --vocab ... --name FIVEWORD_DAYNORM --clamp-ends
# (+ --fine) for both monkeys:
#   1. the reference decoders (Kalman, Wiener, LSTM, GRU; Docker), each monkey in turn, with the final settings
#   2. the Speck SNN with its final recipe (F20_FS3), trained and calibrated (final20_speck.sh, TAG=five)
# then: TAG=five COH=FIVEWORD_DAYNORM bash audio/speck/final20_upload.sh (the LSNN's inputs to Oscar) and the chip
# bundle TAG=five COH=FIVEWORD_DAYNORM bash chip/make_deploy_bundle_audio.sh.
#   bash audio/speck/five_mac.sh > $SNNBCI_SNN_RUNS/audio_five_mac.log 2>&1
source "$(cd "$(dirname "$0")" && pwd)/../../snnbci_env.sh"
set -o pipefail
SD=$(cd "$(dirname "$0")/../.." && pwd)
export TAG=five COH=FIVEWORD_DAYNORM
for m in ${MONKEYS:-Neil Gomez}; do
  echo "== references $m $(date +%H:%M)"
  (cd "$SD/audio" && python3 run_auditory_experiment.py --subject "$m" --region aSTG --date "$COH" \
      --decoders kalman_filter,wiener_filter,lstm_rnn,gru_rnn --epochs 100 --units 1024) || echo "FAILED references $m"
done
echo "== Speck $(date +%H:%M)"
cd "$SD" && bash audio/speck/final20_speck.sh
echo "FIVE MAC DONE $(date +%H:%M)"

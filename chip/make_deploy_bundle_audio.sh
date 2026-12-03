#!/bin/bash
# Builds $SNNBCI_WORKSPACE/speck_deploy_audio.zip: the FINAL audio Speck SNNs (F20_FS3: soft reset, membrane floor -3,
# real 4 ms spikes; audio/speck/runs_final20_speck.txt), monkeys N and G x 3 seeds, on the 20-word cohort
# ALLWORDS_VOCAB20_DAYNORM, each with its own label-free layer-1 factor (sweep.json) and its readout refitted to the chip
# model's firing (audio/speck/final20_speck.sh). Run ON THE MAC:  bash chip/make_deploy_bundle_audio.sh
# On the Speck laptop (conda env "speck"), devkit plugged in (one Speck2f):
#   unzip speck_deploy_audio.zip && cd speck_deploy_audio && bash run.sh check && bash run.sh audio   (~35 min)
# then send back results/ (-> $SNNBCI_WORKSPACE/results_audio_final20/, read by figures/collect_final.AUDIO_SPECK_CHIP).
source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}/../snnbci_env.sh"
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TAG=${TAG:-final20}; COH=${COH:-$([ "${TAG:-final20}" = five ] && echo FIVEWORD_DAYNORM || echo ALLWORDS_VOCAB20_DAYNORM)}   # TAG=five COH=FIVEWORD_DAYNORM: the five-word task (speck_deploy_audio_five.zip)
Z=speck_deploy_audio; [ "$TAG" = final20 ] || Z=speck_deploy_audio_$TAG
DL="$SNNBCI_WORKSPACE"; AD="$SNNBCI_AUDITORY_DATA"; CAL="$DL/final_results/audio_$TAG"
RUN=F20_FS3; RF=refit
T="$(mktemp -d)/$Z"
mkdir -p "$T"/{code/snn-decoders,models/audio,data,results}
rsync -a --exclude __pycache__ --exclude rounds "$REPO/snndec" "$REPO/chip" "$T/code/snn-decoders/"
: > "$T/models/audio/scales.txt"
for m in Neil Gomez; do
  P="$AD/$m/aSTG/$COH/pipeline"; Dp="$T/data/$m/pipeline"; mkdir -p "$Dp"
  cp "$P/features_4ms_counts.npy" "$P/window_targets_test.npy" "$Dp/"            # once per monkey (the 4 ms input)
  python3 -c "
import numpy as np, json
P='$P'; n={k: len(np.load(f'{P}/window_targets_{k}.npy', mmap_mode='r')) for k in ('train', 'valid', 'test')}
json.dump({'n': n, 'W': int(np.load(f'{P}/window_features_train.npy', mmap_mode='r').shape[1])}, open('$Dp/lengths.json', 'w'))"
  for s in s11 s1337 s99; do
    R="$CAL/${m}_${RUN}_$s"; D="$T/models/audio/${m}_${RUN}_$s"; mkdir -p "$D"
    [ -f "$R/$RF/readout_event.npz" ] || { echo "not calibrated yet: $R/$RF (run audio/speck/final20_speck.sh)"; exit 1; }
    cp "$SNNBCI_SNN_RUNS/audio_${TAG}_$m/${RUN}_$s/best.pt" "$D/model.pt"
    cp "$R/$RF/readout_event.npz" "$D/readout_refit.npz"
    echo "${m}_${RUN}_$s $(python3 -c "import json; print(json.load(open('$R/sweep.json'))['chosen_scale'])")" >> "$T/models/audio/scales.txt"
  done
done
cat > "$T/run.sh" <<'RUN'
#!/bin/bash
#   bash run.sh check     packages and the devkit
#   bash run.sh audio     the final audio Speck SNNs, monkeys N and G x 3 seeds, held-out words -> results/audio/
set -eo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"; SD=code/snn-decoders
if [ "${1:-audio}" = check ]; then
  $PY -c "import torch, sinabs, numpy, yaml; print('torch', torch.__version__, '| sinabs', sinabs.__version__)"
  $PY -c "import samna; print('samna', samna.__version__); print('devices:', [d.device_type_name for d in samna.device.get_unopened_devices()])"
  exit 0
fi
mkdir -p results/audio
while read -r name k; do                                  # each network's own label-free layer-1 factor
  m=${name%%_*}; d=models/audio/$name
  $PY -W ignore $SD/chip/audio_chip.py --data "data/$m/pipeline=$d/model.pt=$d/readout_refit.npz" \
      --layer1-scale "$k" --out results/audio/$name.json --save-preds results/audio/preds_$name
done < models/audio/scales.txt
echo "done: send back the results/ folder"
RUN
chmod +x "$T/run.sh"
( cd "$(dirname "$T")" && rm -f "$DL/$Z.zip" && zip -qr "$DL/$Z.zip" "$Z" )
du -h "$DL/$Z.zip"; cat "$T/models/audio/scales.txt"

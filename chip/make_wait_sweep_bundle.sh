#!/bin/bash
# Builds $SNNBCI_WORKSPACE/speck_wait_sweep.zip (2026-12-03): the host's wait per chip step, swept on TRAINING data for
# the four final soft-reset Speck SNNs, to choose the shortest wait that keeps the chip following its network (no
# labels, no test data; chip/wait_sweep.py, speech/scripts/speech_chip.py). Waits (ms): 3 0 0.25 0.5 1 1.5 2 3.
#   motor1  12 sessions (9 of monkey I, every 4th; 3 of L), the 20 training windows per session on this Mac
#   motor2  monkey J's 4 sessions, 10,000 training steps each
#   audio   monkeys N and G x 3 seeds, 10,000 chip steps (40 s) of each day's training recording
#   speech  S3 on one chip, 2 training sentences of each of the 24 sessions
# Run ON THE MAC:  bash chip/make_wait_sweep_bundle.sh
# On the Speck laptop:  unzip speck_wait_sweep.zip && cd speck_wait_sweep && bash run.sh check && bash run.sh all  (~2 h)
# then send back results/ (-> $SNNBCI_WORKSPACE/results_wait_sweep/).
source "$(cd "$(dirname "$0")" && pwd)/../snnbci_env.sh"
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; DL="$SNNBCI_WORKSPACE"; MD="$SNNBCI_MOTOR_DATA/snn_datasets"
[ -z "$(git -C "$REPO" status --porcelain -- chip snndec motor speech)" ] || { echo "commit first"; exit 1; }
F="$REPO/motor/speck_l1_factors_val_soft.txt"
T="$(mktemp -d)/speck_wait_sweep"; mkdir -p "$T"/{snn-bci,motor1,motor2,results}
git -C "$REPO" archive HEAD | tar -x -C "$T/snn-bci"
git -C "$REPO" log -1 --format='%h %s' > "$T/VERSION"

# Motor (I): every 4th session of monkey I, and 3 of monkey L
: > "$T/motor1/sessions.txt"
{ awk '!/^#/ && $1 == "indy" {print $1, $2, $3}' "$F" | awk 'NR % 4 == 1'
  awk '!/^#/ && $1 == "loco" {print $1, $2, $3}' "$F" | awk 'NR % 3 == 1'; } | while read -r subj S k; do
  mkdir -p "$T/motor1/ckpt/$S" "$T/motor1/data/bmi/$subj/mua/$S"           # the path names the experiment and subject
  cp "$DL/motor_val_soft/per_session_delay_soft_binarized_val/$S/best_model_weights.pth" "$T/motor1/ckpt/$S/"
  rsync -a "$MD/bmi/$subj/mua/$S/train" "$T/motor1/data/bmi/$subj/mua/$S/"
  echo "$S $k bmi/$subj" >> "$T/motor1/sessions.txt"
done
# Motor (II)
: > "$T/motor2/sessions.txt"
awk '$1 == "jenkins_m1" {print $2, $3}' "$F" | while read -r S k; do
  mkdir -p "$T/motor2/ckpt/$S" "$T/motor2/data/hkm/jenkins_m1/mua/$S"
  cp "$DL/motor_val_jenkins_soft/per_session_delay_soft_binarized_val/$S/best_model_weights.pth" "$T/motor2/ckpt/$S/"
  rsync -a "$MD/hkm/jenkins_m1/mua/$S/train" "$T/motor2/data/hkm/jenkins_m1/mua/$S/"
  echo "$S $k hkm/jenkins_m1" >> "$T/motor2/sessions.txt"
done
cp "$REPO/motor/snn_training/velocity_scalers.json" "$T/"

# audio and speech: their final deployments (models, layer-1 factors, readouts), then speech's training sentences
bash "$REPO/chip/make_deploy_bundle_audio.sh" >/dev/null
bash "$REPO/chip/make_deploy_bundle_speech_s3.sh" >/dev/null
(cd "$T" && unzip -q "$DL/speck_deploy_audio.zip" && mv speck_deploy_audio audio)
(cd "$T" && unzip -q "$DL/speck_deploy_s3.zip" && mv speck_deploy_s3 speech && rm -rf speech/data && mkdir speech/data)
python3 - "$DL/speech_rebuild/derived/snnData" "$T/speech/data" <<'PY'
import os, sys
import numpy as np
src, dst = sys.argv[1:]
K = 2                                                    # training sentences per session
for s in sorted(d for d in os.listdir(src) if d.startswith('t12')):
    z = np.load(f'{src}/{s}/train.npz')
    fl, ll = z['featureLens'][:K], z['labelLens'][:K]
    os.makedirs(f'{dst}/{s}')
    np.savez(f'{dst}/{s}/train.npz', features=z['features'][:fl.sum()], featureLens=fl,
             labels=z['labels'][:ll.sum()], labelLens=ll, transcriptions=z['transcriptions'][:K])
print('speech: training sentences packed for', len(os.listdir(dst)), 'sessions')
PY

cat > "$T/run.sh" <<'RUN'
#!/bin/bash
# The host's wait per chip step, swept on training data (see snn-bci/chip/make_wait_sweep_bundle.sh). Devkit plugged in,
# nothing else running, sleep disabled:
#   bash run.sh check | motor1 | motor2 | audio | speech | all          results -> results/<task>/
set -eo pipefail
B="$(cd "$(dirname "$0")" && pwd)"; cd "$B"; PY="${PYTHON:-python3}"; WS=snn-bci/chip/wait_sweep.py
WAITS="${WAITS:-3 0 0.25 0.5 1 1.5 2 3}"
what="${1:-check}"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$B/results/run.log"; }
mkdir -p results/{motor1,motor2,audio,speech}
case "$what" in
  check)
    $PY -c "import torch, sinabs; print('torch', torch.__version__, '| sinabs', sinabs.__version__)"
    $PY -c "import samna; print('samna', samna.__version__); print('devices:', [d.device_type_name for d in samna.device.get_unopened_devices()])"
    cat VERSION ;;
  motor1|motor2)
    while read -r S k subj; do
      log "$what $S (layer 1 x$k)"
      $PY -W ignore $WS motor --session "$B/$what/data/$subj/mua/$S" --ckpt "$what/ckpt/$S/best_model_weights.pth" \
          --scalers velocity_scalers.json \
          --scale "$k" --waits $WAITS --out "results/$what/$S.json"
    done < "$what/sessions.txt" ;;
  audio)
    while read -r name k; do
      m=${name%%_*}; log "audio $name (layer 1 x$k)"
      $PY -W ignore $WS audio --pipeline "audio/data/$m/pipeline" --ckpt "audio/models/audio/$name/model.pt" --scale "$k" \
          --waits $WAITS --out "results/audio/$name.json"
    done < audio/models/audio/scales.txt ;;
  speech)
    export PYTHONPATH="$B/speech/code/snn-decoders:$B/speech/code/speech:${PYTHONPATH:-}"
    for w in $WAITS; do
      n=$(ls results/speech | grep -c "^wait_${w}ms" || true)
      log "speech wait $w ms"
      $PY speech/code/speech/scripts/speech_chip.py --ckpt speech/models/S3.pth --data-dir speech/data --mode chip \
          --partition train --max-trials 2 --one-chip --reset-used --reset-settle 2 --scale 1.5 \
          --readout speech/models/S3_readout_refit.pt --wait "$(python3 -c "print($w / 1000)")" \
          --out "results/speech/wait_${w}ms_run$((n + 1)).json"
    done ;;
  all) for t in motor2 motor1 audio speech; do bash "$B/run.sh" "$t"; done ;;
  *) echo "usage: bash run.sh check | motor1 | motor2 | audio | speech | all"; exit 1 ;;
esac
log "done: $what"
RUN
chmod +x "$T/run.sh"
(cd "$(dirname "$T")" && rm -f "$DL/speck_wait_sweep.zip" && zip -qr "$DL/speck_wait_sweep.zip" speck_wait_sweep)
du -h "$DL/speck_wait_sweep.zip"; cat "$T/VERSION" "$T/motor1/sessions.txt" "$T/motor2/sessions.txt"; echo "bundle: $T"

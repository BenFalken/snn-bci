#!/bin/bash
# Builds $SNNBCI_WORKSPACE/speck_wait_followup.zip (2026-12-03): after the wait sweep (agreement still rising at 3 ms,
# spikes late but not lost), two tests on the same training data and networks as speck_wait_sweep.zip:
#   longer waits   3 4 6 10 3 ms: where does the chip's agreement with its network level off?
#   arrival probe  at waits 0, 1 and 3 ms the host polls the chip through every step and logs each spike's laptop
#                  arrival time and the chip's own timestamp: the delay (anchored to the simulated chip, no labels),
#                  and agreement when spikes are binned by the chip's clock or shifted back by that delay
#   motor2 4 sessions, audio N and G (seed 11), motor1 3 sessions; speech at 6 and 10 ms
# Run ON THE MAC (after make_wait_sweep_bundle.sh has built speck_wait_sweep.zip):
#   bash chip/make_wait_followup_bundle.sh
# On the Speck laptop:  unzip speck_wait_followup.zip && cd speck_wait_followup && bash run.sh all   (~1.5 h)
source "$(cd "$(dirname "$0")" && pwd)/../snnbci_env.sh"
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; DL="$SNNBCI_WORKSPACE"
[ -z "$(git -C "$REPO" status --porcelain -- chip snndec)" ] || { echo "commit first"; exit 1; }
T="$(mktemp -d)"; (cd "$T" && unzip -q "$DL/speck_wait_sweep.zip" && mv speck_wait_sweep speck_wait_followup)
T="$T/speck_wait_followup"; rm -rf "$T/snn-bci" "$T/results" && mkdir -p "$T/snn-bci" "$T/results"
git -C "$REPO" archive HEAD | tar -x -C "$T/snn-bci"
git -C "$REPO" log -1 --format='%h %s' > "$T/VERSION"
cat > "$T/run.sh" <<'RUN'
#!/bin/bash
# Follow-up to the wait sweep (see snn-bci/chip/make_wait_followup_bundle.sh). Devkit plugged in, nothing else running:
#   bash run.sh check | motor2 | audio | motor1 | speech | all          results -> results/<task>/
set -eo pipefail
B="$(cd "$(dirname "$0")" && pwd)"; cd "$B"; PY="${PYTHON:-python3}"; WS=snn-bci/chip/wait_sweep.py
W=(--waits 3 4 6 10 3 --probe-waits 0 1 3)
what="${1:-check}"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$B/results/run.log"; }
mkdir -p results/{motor1,motor2,audio,speech}
motor() {   # $1 = motor1|motor2, $2 = how many sessions
  head -n "$2" "$1/sessions.txt" | while read -r S k subj; do
    log "$1 $S (layer 1 x$k)"
    $PY -W ignore $WS motor --session "$B/$1/data/$subj/mua/$S" --ckpt "$1/ckpt/$S/best_model_weights.pth" \
        --scalers velocity_scalers.json --scale "$k" "${W[@]}" --out "results/$1/$S.json"
  done; }
case "$what" in
  check)
    $PY -c "import samna; print('samna', samna.__version__); print('devices:', [d.device_type_name for d in samna.device.get_unopened_devices()])"
    cat VERSION ;;
  motor2) motor motor2 4 ;;
  motor1) motor motor1 3 ;;
  audio)
    grep "_s11 " audio/models/audio/scales.txt | while read -r name k; do
      m=${name%%_*}; log "audio $name (layer 1 x$k)"
      $PY -W ignore $WS audio --pipeline "audio/data/$m/pipeline" --ckpt "audio/models/audio/$name/model.pt" \
          --scale "$k" "${W[@]}" --out "results/audio/$name.json"
    done ;;
  speech)
    export PYTHONPATH="$B/speech/code/snn-decoders:$B/speech/code/speech:${PYTHONPATH:-}"
    for w in 6 10; do
      log "speech wait $w ms"
      $PY speech/code/speech/scripts/speech_chip.py --ckpt speech/models/S3.pth --data-dir speech/data --mode chip \
          --partition train --max-trials 2 --one-chip --reset-used --reset-settle 2 --scale 1.5 \
          --readout speech/models/S3_readout_refit.pt --wait "$(python3 -c "print($w / 1000)")" \
          --out "results/speech/wait_${w}ms_run1.json"
    done ;;
  all) for t in motor2 audio motor1 speech; do bash "$B/run.sh" "$t"; done ;;
  *) echo "usage: bash run.sh check | motor2 | audio | motor1 | speech | all"; exit 1 ;;
esac
log "done: $what"
RUN
chmod +x "$T/run.sh"
(cd "$(dirname "$T")" && rm -f "$DL/speck_wait_followup.zip" && zip -qr "$DL/speck_wait_followup.zip" speck_wait_followup)
du -h "$DL/speck_wait_followup.zip"; cat "$T/VERSION"; echo "bundle: $T"

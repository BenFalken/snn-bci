#!/bin/bash
# Builds $SNNBCI_WORKSPACE/speck_stream.zip (2026-12-06): can the chip run with NO wait? devkit_diag showed the devkit's
# stopwatch timestamps work (earlier runs left them off) and that the ~10 ms delay is the devkit's USB transport. Here
# each deployed network streams its TRAINING input in real time (one step every 4 ms, as a BCI would), the host never
# waits, and every output spike is filed under its step by the devkit's timestamp (chip/wait_sweep.py --stream-ms).
# The lockstep 3 ms loop runs first on the same data, for comparison. Motor (II) 4 sessions, audio N and G (seed 11),
# Motor (I) 3 sessions; same networks and data as speck_wait_sweep.zip. Final results are not touched.
# Run ON THE MAC (speck_wait_sweep.zip already built):  bash chip/make_stream_bundle.sh
# On the Speck laptop:  unzip speck_stream.zip && cd speck_stream && bash run.sh all   (~25 min); send back results/
source "$(cd "$(dirname "$0")" && pwd)/../snnbci_env.sh"
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; DL="$SNNBCI_WORKSPACE"
[ -z "$(git -C "$REPO" status --porcelain -- chip snndec)" ] || { echo "commit first"; exit 1; }
T="$(mktemp -d)"; (cd "$T" && unzip -q "$DL/speck_wait_sweep.zip" && mv speck_wait_sweep speck_stream)
T="$T/speck_stream"; rm -rf "$T/snn-bci" "$T/results" "$T/speech" && mkdir -p "$T/snn-bci" "$T/results"
git -C "$REPO" archive HEAD | tar -x -C "$T/snn-bci"
git -C "$REPO" log -1 --format='%h %s' > "$T/VERSION"
cat > "$T/run.sh" <<'RUN'
#!/bin/bash
# Real-time streaming with no wait (see snn-bci/chip/make_stream_bundle.sh). Devkit plugged in, nothing else running:
#   bash run.sh check | motor2 | audio | motor1 | all          results -> results/<task>/
set -eo pipefail
B="$(cd "$(dirname "$0")" && pwd)"; cd "$B"; PY="${PYTHON:-python3}"; WS=snn-bci/chip/wait_sweep.py
W=(--waits 3 --stream-ms 4)
what="${1:-check}"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$B/results/run.log"; }
mkdir -p results/{motor1,motor2,audio}
motor() {
  head -n "$2" "$1/sessions.txt" | while read -r S k subj; do
    log "$1 $S (layer 1 x$k)"
    $PY -W ignore $WS motor --session "$B/$1/data/$subj/mua/$S" --ckpt "$1/ckpt/$S/best_model_weights.pth" \
        --scalers velocity_scalers.json --scale "$k" "${W[@]}" --out "results/$1/$S.json" 2>&1 | tee -a results/run.log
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
          --scale "$k" "${W[@]}" --out "results/audio/$name.json" 2>&1 | tee -a results/run.log
    done ;;
  all) for t in motor2 audio motor1; do bash "$B/run.sh" "$t"; done ;;
  *) echo "usage: bash run.sh check | motor2 | audio | motor1 | all"; exit 1 ;;
esac
log "done: $what"
RUN
chmod +x "$T/run.sh"
(cd "$(dirname "$T")" && rm -f "$DL/speck_stream.zip" && zip -qr "$DL/speck_stream.zip" speck_stream)
du -h "$DL/speck_stream.zip"; cat "$T/VERSION"

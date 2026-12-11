#!/bin/bash
# Builds $SNNBCI_WORKSPACE/speck_latency_all.zip: everything the latency and energy figures need, packed fresh for the
# Speck laptop (2026-12-03), so nothing older on the laptop is used:
#   snn-bci/      the committed code (git archive HEAD)
#   roundtrip     chip/roundtrip.py: the devkit's round-trip delay, the chip's share apart from the interface's
#   bench         chip/final_bench.py: every CPU decoder at its final size, one thread, RAPL energy (two runs)
#   motor1/       Motor (I) Speck SNNs, soft reset (make_deploy_bundle_motor_soft.sh), 45 sessions
#   motor2/       Motor (II) Speck SNNs, soft reset (make_deploy_bundle_jenkins_soft.sh), 4 sessions
#   audio/        audio Speck SNNs, final20 (make_deploy_bundle_audio.sh), monkeys N and G x 3 seeds
#   speech/       speech S3 (make_deploy_bundle_speech_s3.sh), V2+C's three networks on one chip
# Motor (I)'s test trials are not on the Mac: with MOTOR_DATA set to a folder holding snn_datasets/bmi/{indy,loco}/
# mua/<session>/{train,test} (fetched from Oscar's motor data), they are packed too; otherwise run.sh motor1 takes the
# laptop's own speck_per_session/data folder (the same files the final run read).
#
# Run ON THE MAC, from a clean checkout:   [MOTOR_DATA=...] [BUNDLE_NAME=...] bash chip/make_latency_bundle.sh
# 2026-12-11: BUNDLE_NAME=speck_full_validation with MOTOR_DATA = the unpacked speck_per_session.zip's data/ folder
# builds the self-contained full validation bundle (every experiment's chip results on its full test data). Motor (I)'s
# test trials are the last 10% of each dataset/bmi/<subj>/mua/<session>_binning.h5, which that folder holds.
# On the Speck laptop (conda env "speck"), devkit plugged in, nothing else running, sleep disabled:
#   unzip speck_latency_all.zip && cd speck_latency_all && bash run.sh check && bash run.sh all [MOTOR_DATA]  (~6.5 h)
# then send back results/ (-> $SNNBCI_WORKSPACE/results_latency_2026_12/; final fidelity results are not touched).
source "$(cd "$(dirname "$0")" && pwd)/../snnbci_env.sh"
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; DL="$SNNBCI_WORKSPACE"
[ -z "$(git -C "$REPO" status --porcelain -- chip snndec motor speech audio)" ] || { echo "commit first"; exit 1; }
NAME="${BUNDLE_NAME:-speck_latency_all}"
T="$(mktemp -d)/$NAME"; mkdir -p "$T/snn-bci" "$T/results"
git -C "$REPO" archive HEAD | tar -x -C "$T/snn-bci"
git -C "$REPO" log -1 --format='%h %s' > "$T/VERSION"

# the four final deployments, each built by its own script, then unpacked here
bash "$REPO/chip/make_deploy_bundle_motor_soft.sh" >/dev/null
bash "$REPO/chip/make_deploy_bundle_jenkins_soft.sh" >/dev/null
bash "$REPO/chip/make_deploy_bundle_audio.sh" >/dev/null
bash "$REPO/chip/make_deploy_bundle_speech_s3.sh" >/dev/null
for p in "motor1 speck_deploy_motor_soft" "motor2 speck_deploy_jenkins_soft" "audio speck_deploy_audio" "speech speck_deploy_s3"; do
  set -- $p
  (cd "$T" && unzip -q "$DL/$2.zip" && mv "$2" "$1")
done
if [ -n "${MOTOR_DATA:-}" ]; then
  for s in indy loco; do
    [ -n "$(ls "$MOTOR_DATA"/snn_datasets/bmi/$s/mua/*/test 2>/dev/null | head -1)$(ls "$MOTOR_DATA"/dataset/bmi/$s/mua/*_binning.h5 2>/dev/null | head -1)" ] \
      || { echo "no test data in $MOTOR_DATA ($s): neither mua/*/test splits nor dataset/*_binning.h5"; exit 1; }
  done
  mkdir -p "$T/motor1/data/snn_datasets/bmi"
  rsync -a "$MOTOR_DATA/snn_datasets/bmi/indy" "$MOTOR_DATA/snn_datasets/bmi/loco" "$T/motor1/data/snn_datasets/bmi/"
  [ -d "$MOTOR_DATA/dataset" ] && rsync -a "$MOTOR_DATA/dataset" "$T/motor1/data/"
fi

cat > "$T/run.sh" <<'RUN'
#!/bin/bash
# Latency and energy of every decoder, fresh (see snn-bci/chip/make_latency_bundle.sh). Run in this order, with the
# devkit plugged in, nothing else running, and sleep disabled (sudo systemctl mask sleep.target, or keep the lid open):
#   bash run.sh check               packages, the devkit, RAPL access
#   bash run.sh roundtrip           the devkit's round trip: one event through a relay network of 1 and 4 layers,
#                                   idle and under load, so the chip's share and the interface's can be told apart
#                                   (~5 min; chip/roundtrip.py)
#   bash run.sh bench               every CPU decoder, two 10 s runs each, RAPL idle-subtracted (~15 min)
#   bash run.sh motor2              Motor (II), 4 sessions on the chip (~30 min)
#   bash run.sh audio               audio, 2 monkeys x 3 seeds (~35 min)
#   bash run.sh speech              speech, all 680 test sentences (~1.5 h)
#   bash run.sh motor1 [DATA]       Motor (I), 45 sessions (~3 h); DATA = the packed data (default) or the laptop's
#                                   speck_per_session/data folder
#   bash run.sh all [DATA]          all of the above, in that order
# Results: results/{bench,motor1,motor2,audio,speech}/ -> send back the whole results/ folder.
set -eo pipefail
B="$(cd "$(dirname "$0")" && pwd)"; cd "$B"; PY="${PYTHON:-python3}"
what="${1:-check}"; shift || true
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$B/results/run.log"; }
mkdir -p results
case "$what" in
  check)
    $PY -c "import torch, sinabs, numpy, yaml; print('torch', torch.__version__, '| sinabs', sinabs.__version__)"
    $PY -c "import samna; print('samna', samna.__version__); print('devices:', [d.device_type_name for d in samna.device.get_unopened_devices()])"
    if cat /sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj >/dev/null 2>&1; then echo "RAPL: readable"
    else echo "RAPL: NOT readable. Run: sudo chmod a+r /sys/class/powercap/intel-rapl/intel-rapl:*/energy_uj"; fi
    cat VERSION
    ;;
  roundtrip)
    log "roundtrip"; $PY -W ignore snn-bci/chip/roundtrip.py --out results/roundtrip.json ;;
  bench)
    mkdir -p results/bench; uname -a > results/bench/machine.txt; lscpu >> results/bench/machine.txt 2>/dev/null || true
    for r in 1 2; do
      log "bench run $r"
      $PY -W ignore snn-bci/chip/final_bench.py --seconds 10 --out results/bench/final_bench_run$r.json
    done
    ;;
  motor2)
    log "motor2"; (cd motor2 && bash run.sh); rm -rf results/motor2; cp -r motor2/results results/motor2 ;;
  audio)
    log "audio"; (cd audio && bash run.sh audio); rm -rf results/audio; cp -r audio/results results/audio ;;
  speech)
    log "speech"; (cd speech && bash run.sh full); rm -rf results/speech; cp -r speech/results results/speech ;;
  motor1)
    D="${1:-$B/motor1/data}"
    log "motor1 (data: $D)"; (cd motor1 && bash run.sh motor "$D"); rm -rf results/motor1; cp -r motor1/results results/motor1 ;;
  all)
    for w in roundtrip bench motor2 audio speech; do bash "$B/run.sh" "$w"; done
    bash "$B/run.sh" motor1 "$@"
    ;;
  *) echo "usage: bash run.sh check | roundtrip | bench | motor2 | audio | speech | motor1 [DATA] | all [DATA]"; exit 1 ;;
esac
log "done: $what (send back $B/results)"
RUN
chmod +x "$T/run.sh"
(cd "$(dirname "$T")" && rm -f "$DL/$NAME.zip" && zip -qr "$DL/$NAME.zip" "$NAME")
du -h "$DL/$NAME.zip"; cat "$T/VERSION"; echo "bundle: $T"

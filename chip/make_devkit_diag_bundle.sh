#!/bin/bash
# Builds $SNNBCI_WORKSPACE/speck_devkit_diag.zip (2026-12-06): chip/devkit_diag.py and the committed code it needs, to
# find where the devkit's ~10 ms output delay comes from (stopwatch timestamps, blocking reads, fast_output).
# Run ON THE MAC:  bash chip/make_devkit_diag_bundle.sh
# On the Speck laptop (conda env "speck"), devkit plugged in, nothing else running (~5 min):
#   unzip speck_devkit_diag.zip && cd speck_devkit_diag && bash run.sh
# then send back results/devkit_diag.json (and run.log).
source "$(cd "$(dirname "$0")" && pwd)/../snnbci_env.sh"
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; DL="$SNNBCI_WORKSPACE"
[ -z "$(git -C "$REPO" status --porcelain -- chip snndec)" ] || { echo "commit first"; exit 1; }
T="$(mktemp -d)/speck_devkit_diag"; mkdir -p "$T/snn-bci" "$T/results"
git -C "$REPO" archive HEAD chip snndec | tar -x -C "$T/snn-bci"
git -C "$REPO" log -1 --format='%h %s' > "$T/VERSION"
cat > "$T/run.sh" <<'RUN'
#!/bin/bash
set -eo pipefail
B="$(cd "$(dirname "$0")" && pwd)"; cd "$B"; PY="${PYTHON:-python3}"; mkdir -p results
$PY -c "import samna; print('devices:', [d.device_type_name for d in samna.device.get_unopened_devices()])"
$PY -W ignore snn-bci/chip/devkit_diag.py --out results/devkit_diag.json 2>&1 | tee results/run.log
echo "done: send back $B/results"
RUN
chmod +x "$T/run.sh"
(cd "$(dirname "$T")" && rm -f "$DL/speck_devkit_diag.zip" && zip -qr "$DL/speck_devkit_diag.zip" speck_devkit_diag)
du -h "$DL/speck_devkit_diag.zip"; cat "$T/VERSION"

#!/bin/bash
# EXPLORATORY (2026-12-11), ON THE MAC, from the repository root: all 96 channels on the FINAL audio Speck recipe
# (runs_relax_audio.txt: X96D9, X96D5), trained and calibrated exactly as the final network (final20_speck.sh: label-free
# layer-1 sweep, readout refit), then scored per test word against F20_FS3. Writes only new folders:
#   networks     $SNNBCI_SNN_RUNS/audio_relax96_<M>/<run>/
#   calibration  $SNNBCI_WORKSPACE/final_results/audio_relax96/<M>_<run>/
#   bash audio/speck/rounds/relax_audio.sh > $SNNBCI_SNN_RUNS/audio_relax96.log 2>&1
set -o pipefail
cd "$(dirname "$0")/../../.."
TAG=relax96 LIST=audio/speck/rounds/runs_relax_audio.txt P=${P:-4} bash audio/speck/final20_speck.sh
python3 audio/speck/rounds/relax_audio_summary.py

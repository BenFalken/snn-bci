#!/bin/bash
# The last step of the paper: once the final audio results are in, rebuild every audio table, statistic, figure and
# number in the text, copy them into the paper folder and compile it. From the repository root:
#   PAPER=~/Downloads/paper_final bash figures/finalize_audio.sh
# Before it (each prints what it needs if run early):
#   1. LSNN arms scored:    bash audio/speck/final20_eval.sh   (then set collect_final.AUDIO_LSNN_RUN to the arm chosen
#                           on the per-monkey VALIDATION word identification it prints)
#   2. Speck calibrated:    audio/speck/final20_speck.sh (runs on its own after the reference decoders)
#   3. Speck on the chip:   bash chip/make_deploy_bundle_audio.sh, run on the devkit, results/ copied to
#                           $SNNBCI_WORKSPACE/results_audio_final20/
# The videos (Supplementary videos 3-5) are separate and slow: see the end of this script's output.
source "$(cd "$(dirname "$0")" && pwd)/../snnbci_env.sh"
set -eo pipefail
cd "$(dirname "$0")"
PAPER=${PAPER:-$HOME/Downloads/paper_final}
python3 - <<'PY'
import sys
from collect_final import AUDIO_LSNN_RUN, AUDIO_SPECK_CHIP, audio_lsnn_preds, audio_speck_chip_preds, audio_pipeline
miss = [str(p) for m in ("Neil", "Gomez") for s in ("s1337", "s11", "s99")
        for p in (audio_lsnn_preds(m, s), audio_speck_chip_preds(m, s)) if not p.is_file()]
miss += [str(audio_pipeline(m) / f"{d}_predict_test.npy") for m in ("Neil", "Gomez")
         for d in ("kalman_filter", "wiener_filter", "lstm_rnn", "gru_rnn") if not (audio_pipeline(m) / f"{d}_predict_test.npy").is_file()]
if miss:
    sys.exit("not ready, missing:\n  " + "\n  ".join(miss))
print(f"all final audio outputs present (LSNN arm {AUDIO_LSNN_RUN})")
PY
step() { echo "== $* ($(date +%H:%M))"; python3 -W ignore "$@"; }
step collect_audio_intelligibility.py --split valid --jobs 8
step collect_audio_intelligibility.py --split test --jobs 8
step collect_audio_estoi.py
step collect_audio_fidelity.py
step collect_four.py
step collect_final.py
step collect_fine_ops.py
step collect_speck_ops.py
step stats_tests.py
step fig_results.py
step fig_audio_intel.py
step fig_calibration.py
step paper_numbers.py --out "$PAPER/paper_numbers.tex"
cp data/stats_motor.tex data/stats_audio.tex data/stats_speech.tex "$PAPER/"
for f in fig_results_fidelity fig_results_latency fig_results_energy fig_audio_intel fig_calibration; do
  cp "figures/$f.pdf" "$PAPER/figures/$f.pdf"
done
T=${TECTONIC:-$HOME/Downloads/paper_figures/.tex-env/bin/tectonic}
if [ -x "$T" ]; then (cd "$PAPER" && "$T" main.tex >/dev/null && "$T" supplement.tex >/dev/null) && echo "compiled $PAPER/main.pdf, supplement.pdf"; fi
cat <<'TXT'

Done. Read the "claims" list above: any NO means a sentence's wording no longer fits the numbers.
Videos (Supplementary videos 3-5, ~1 h each, Docker running), from figures/:
  python3 video_audio_words.py --all --within --subject Neil  --output figures/video_audio_words_final_Neil.mp4
  python3 video_audio_words.py --all --within --subject Gomez --output figures/video_audio_words_final_Gomez.mp4
  python3 video_audio_cohort.py
TXT

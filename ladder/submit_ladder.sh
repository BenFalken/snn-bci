#!/bin/bash
# The component ladder (ladder/make_ladder.py), ON OSCAR, from the repository root:
#   bash ladder/submit_ladder.sh                 motor, audio (CPU arrays) and speech (GPU, the speech trainer)
#   ONLY=motor|audio|speech bash ladder/submit_ladder.sh
# Before: on the Mac, python3 ladder/make_ladder.py once the audio LSNN arm is chosen (collect_final.AUDIO_LSNN_RUN),
# commit, then git pull here. The audio data is already on Oscar (scratch/audio_final20_data/Neil, from
# audio/speck/final20_upload.sh); motor and speech read the data the final runs used.
#   networks   $SNNBCI_OSCAR_HOME/scratch/ladder_{motor,audio}/<name>/   speech: $SNNBCI_OSCAR_SCRATCH/derived/snns/ladder_speech/
#   progress   bash ladder/ladder_check.sh
source "$(cd "$(dirname "$0")" && pwd)/../snnbci_env.sh"
set -eo pipefail
mkdir -p ladder/logs
n() { grep -cv '^[[:space:]]*\(#\|$\)' "$1"; }
if [ -z "$ONLY" ] || [ "$ONLY" = motor ]; then         # 54 short runs (one session each)
  sbatch -J LADDER_M --time=12:00:00 -c 2 --array=0-$(( $(n ladder/runs_motor.txt) - 1 ))%20 \
      --export=ALL,RUNS=ladder/runs_motor.txt,ROOT=$SNNBCI_OSCAR_HOME/scratch/ladder_motor ladder/run_ladder.sbatch
fi
if [ -z "$ONLY" ] || [ "$ONLY" = audio ]; then         # 18 runs, at most 30 epochs (LSNN ~15 h each at 2 CPUs, Speck less)
  for f in $SNNBCI_OSCAR_HOME/scratch/audio_final20_data/Neil/features_4ms_counts_daynorm.npy; do
    [ -f "$f" ] || { echo "audio data missing ($f): run audio/speck/final20_upload.sh on the Mac"; exit 1; }
  done
  sbatch -J LADDER_A --time=36:00:00 -c 2 --array=0-$(( $(n ladder/runs_audio.txt) - 1 )) \
      --export=ALL,RUNS=ladder/runs_audio.txt,ROOT=$SNNBCI_OSCAR_HOME/scratch/ladder_audio ladder/run_ladder.sbatch
fi
if [ -z "$ONLY" ] || [ "$ONLY" = speech ]; then        # 9 runs, 3 per GPU, 48 epochs, the trainer's 8 sessions
  (cd speech/scripts && mkdir -p snn_logs && R=configs/ladder_speech.txt && \
   sbatch -J LADDER_S --export=ALL,BASE_DIR=$SNNBCI_OSCAR_SCRATCH,RUNS=$R,PACK=3,EPOCHS=48 \
       --array=0-$(( ($(n $R) + 2) / 3 - 1 )) run_snn_configs.sbatch)
fi

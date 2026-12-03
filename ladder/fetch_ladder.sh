#!/bin/bash
# Copies the component ladder's networks and logs from Oscar to the Mac in ONE rsync (one Duo prompt: run it in your
# own Terminal), from the repository root:   bash ladder/fetch_ladder.sh     then:   python3 ladder/score_ladder.py
# Mirrors the Oscar home's layout under $SNNBCI_SNN_RUNS/ladder_fetch/:
#   scratch/ladder_{motor,audio}/<name>/{best.pt,train.log,done}
#   snn-bci/speech/scripts/snn_logs/SNN_RUN_<job>_<line>.out     (speech: per epoch the test CTC loss and greedy PER)
#   <speech scratch>/derived/snns/ladder_speech/<NN>_<name>/flags.txt
# LADDER_SPEECH_JOB: the speech ladder's job id(s), comma-separated (default 9943915, submitted 2026-12-02).
# Safe to rerun: rsync copies only what changed. --copy-dirlinks: ~/scratch on Oscar is a symlink to the scratch filesystem.
source "$(cd "$(dirname "$0")" && pwd)/../snnbci_env.sh"
set -eo pipefail
REMOTE="$SNNBCI_OSCAR_USER@ssh.ccv.brown.edu"
DEST="$SNNBCI_SNN_RUNS/ladder_fetch"; mkdir -p "$DEST"
SCR="${SNNBCI_OSCAR_SCRATCH#"$SNNBCI_OSCAR_HOME"/}"        # the speech scratch, relative to the Oscar home
F=(--include='/scratch/')
for e in motor audio; do
  F+=(--include="/scratch/ladder_$e/" --include="/scratch/ladder_$e/*/"
      --include="/scratch/ladder_$e/*/best.pt" --include="/scratch/ladder_$e/*/train.log" --include="/scratch/ladder_$e/*/done")
done
F+=(--include='/snn-bci/' --include='/snn-bci/speech/' --include='/snn-bci/speech/scripts/'
    --include='/snn-bci/speech/scripts/snn_logs/'
    --include='/snn-bci/ladder/' --include='/snn-bci/ladder/results/'
    --include='/snn-bci/ladder/results/ladder_scores_motor.csv')     # sbatch ladder/score_motor.sbatch (Oscar)
for j in $(echo "${LADDER_SPEECH_JOB:-9943915}" | tr ',' ' '); do
  F+=(--include="/snn-bci/speech/scripts/snn_logs/SNN_RUN_${j}_*.out")
done
p=""; for part in $(echo "$SCR/derived/snns/ladder_speech" | tr '/' ' '); do p="$p/$part"; F+=(--include="$p/"); done
F+=(--include="/$SCR/derived/snns/ladder_speech/*/" --include="/$SCR/derived/snns/ladder_speech/*/flags.txt")
rsync -av --copy-dirlinks --prune-empty-dirs "${F[@]}" --exclude='*' "$REMOTE:$SNNBCI_OSCAR_HOME/" "$DEST/"
echo "fetched into $DEST; score with: python3 ladder/score_ladder.py"

#!/bin/bash
# Copies the component ladder's networks and logs from Oscar to the Mac in ONE rsync (one Duo prompt: run it in your
# own Terminal), from the repository root:   bash ladder/fetch_ladder.sh     then:   python3 ladder/score_ladder.py
# Mirrors the Oscar home's layout under $SNNBCI_SNN_RUNS/ladder_fetch/:
#   scratch/ladder_{motor,audio}/<name>/{best.pt,train.log,done}
#   snn-bci/speech/scripts/snn_logs/SNN_RUN_<job>_<line>.out     (speech: per epoch the test CTC loss and greedy PER)
#   <speech scratch>/derived/snns/ladder_speech/<NN>_<name>/flags.txt
# LADDER_SPEECH_JOB: the speech ladder's job id(s), comma-separated (default 9943915, submitted 2026-12-02).
# Safe to rerun: rsync copies only what changed.
source "$(cd "$(dirname "$0")" && pwd)/../snnbci_env.sh"
set -eo pipefail
REMOTE="$SNNBCI_OSCAR_USER@ssh.ccv.brown.edu"
DEST="$SNNBCI_SNN_RUNS/ladder_fetch"; mkdir -p "$DEST"
H="$SNNBCI_OSCAR_HOME"
# One ssh connection for every copy below (one Duo prompt). Each source is named in full, so the ~/scratch symlink is
# resolved by the remote path rather than by rsync's filters.
CTL="$HOME/.ssh/ladder_fetch_%r@%h:%p"
SSH="ssh -o ControlMaster=auto -o ControlPath=$CTL -o ControlPersist=120"
trap '$SSH -O exit "$REMOTE" 2>/dev/null || true' EXIT
R=(rsync -av --prune-empty-dirs -e "$SSH")
KEEP=(--include='*/' --include='best.pt' --include='train.log' --include='done' --exclude='*')
mkdir -p "$DEST/scratch" "$DEST/snn-bci/ladder/results" "$DEST/snn-bci/speech/scripts/snn_logs"
for e in motor audio; do
  "${R[@]}" "${KEEP[@]}" "$REMOTE:$H/scratch/ladder_$e" "$DEST/scratch/"
done
"${R[@]}" "$REMOTE:$H/snn-bci/ladder/results/ladder_scores_motor.csv" "$DEST/snn-bci/ladder/results/"  # score_motor.sbatch
for j in $(echo "${LADDER_SPEECH_JOB:-9943915}" | tr ',' ' '); do
  "${R[@]}" --include="SNN_RUN_${j}_*.out" --exclude='*' "$REMOTE:$H/snn-bci/speech/scripts/snn_logs/" \
      "$DEST/snn-bci/speech/scripts/snn_logs/"
done
SP="${SNNBCI_OSCAR_SCRATCH#"$H"/}/derived/snns/ladder_speech"; mkdir -p "$DEST/$SP"
"${R[@]}" --include='*/' --include='flags.txt' --exclude='*' "$REMOTE:$SNNBCI_OSCAR_SCRATCH/derived/snns/ladder_speech/" \
    "$DEST/$SP/"
for e in motor audio; do
  echo "ladder_$e: $(ls -d "$DEST/scratch/ladder_$e"/*/done 2>/dev/null | wc -l | xargs) finished runs fetched"
done
echo "fetched into $DEST; score with: python3 ladder/score_ladder.py"

#!/bin/bash
# What is running on Oscar for the paper, in priority order, and the one next step. From anywhere on Oscar:
#   bash ~/snn-bci/oscar_check.sh            (VERBOSE=1: also every ladder run)
# Stages (2026-12-02):
#   1. five-word audio LSNN    AUDIO_FIVE_N/_G   scratch/audio_five_<M>/<run>/            (audio/speck/final20_submit.sh)
#   2. component ladders       LADDER_A/_M/_S    every run's state below                  (ladder/README.md)
# Finished (one line): the final 20-word audio LSNN (AUDIO_F20), the Motor (I) data rebuild (REBUILD_MUA8, motor/
# sbatch_scripts/rebuild_mua8.sbatch) and readout refit (MOTOR1_REFIT, chip/motor1_soft_refit.sbatch). Older checks: git tag pre-cleanup-2026-12-01.
source "$(dirname "$0")/snnbci_env.sh" >/dev/null 2>&1
H=$SNNBCI_OSCAR_HOME; MD=$SNNBCI_OSCAR_MOTOR_DATA; REPO="$(cd "$(dirname "$0")" && pwd)"
Q=$(squeue -u "$USER" -h -r -o "%i|%j|%T|%M|%r" 2>/dev/null)
# array tasks of one job name by state
qcount() { echo "$Q" | awk -F'|' -v n="$1" '$2 == n {if ($3 == "RUNNING") r++; else if ($5 ~ /[Hh]eld/) h++; else p++}
                                     END {printf "%d running, %d queued, %d held", r, p, h}'; }
inq() { echo "$Q" | awk -F'|' -v n="$1" '$2 == n' | grep -q .; }
NEXT=()

# ---- 1. five-word audio LSNN
echo "== 1. five-word audio LSNN (F20S, 3 seeds per monkey)   N: $(qcount AUDIO_FIVE_N); G: $(qcount AUDIO_FIVE_G)"
five_done=0
for m in Neil Gomez; do
  line="  $m:"
  for s in s1337 s11 s99; do
    d="$H/scratch/audio_five_$m/F20S_$s"; log="$d/train.log"
    ep=$(grep -a "^epoch" "$log" 2>/dev/null | tail -1 | awk '{print $2}' | cut -d/ -f1)
    best=$(grep -a "^epoch" "$log" 2>/dev/null | grep -o "r_valid [0-9.]*" | awk '{print $2}' | sort -n | tail -1)
    if [ -f "$d/done" ]; then st="done"; five_done=$((five_done + 1)); elif [ -n "$ep" ]; then st="ep $ep"; else st="waiting"; fi
    err=$(grep -aE "Error|Traceback|Killed|DUE TO TIME" "$log" 2>/dev/null | tail -1 | cut -c1-40)
    line+="   $s ${st}${best:+ (r $best)}${err:+ !! $err}"
  done
  echo "$line"
done
[ "$five_done" -eq 6 ] && NEXT+=("Mac (your Terminal): cd ~/Documents/GitHub/snn-bci && TAG=five FETCH_ONLY=1 bash audio/speck/final20_eval.sh")

# ---- 4. ladders
echo "== 2. ladders (released 2026-12-02)   audio: $(qcount LADDER_A); motor: $(qcount LADDER_M); speech: $(qcount LADDER_S)"
echo "$Q" | awk -F'|' '$2 ~ /^LADDER/ && $3 != "RUNNING" {print "   not running: " $1 " " $2 " " $3 " (" $5 ")"}' | head -8
LC=$(bash "$REPO/ladder/ladder_check.sh"); echo "$LC" | grep -v "^ *[0-9_]* *LADDER\|VERBOSE"
RQ=$(echo "$Q" | awk -F'|' '$2 ~ /^LADDER/ && $5 ~ /requeued held|JobHeldAdmin|launch failed/ {print $1}' | xargs)
[ -n "$RQ" ] && NEXT+=("Oscar: release the tasks Slurm requeued held after a node failure: scontrol release $RQ")
echo "$LC" | grep -q "== motor: 54 of 54 done" && [ ! -s "$REPO/ladder/results/ladder_scores_motor.csv" ] && ! inq LADDER_SCORE_M && \
  NEXT+=("Oscar: score the motor ladder (test splits are only here): cd ~/snn-bci && sbatch ladder/score_motor.sbatch")

# ---- finished
f20=$(ls -d "$H"/scratch/audio_final20_{Neil,Gomez}/*/done 2>/dev/null | wc -l | xargs)
echo "== done: final 20-word audio LSNN ($f20 of 12); Motor (I) data rebuild and readout refit (applied on the Mac)"

echo
echo "== next"
if [ ${#NEXT[@]} -eq 0 ]; then echo "- nothing: check back later"; else for n in "${NEXT[@]}"; do echo "- $n"; done; fi
exit 0

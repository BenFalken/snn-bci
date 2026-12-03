#!/bin/bash
# What is running on Oscar for the paper, in priority order, and the one next step. From anywhere on Oscar:
#   bash ~/snn-bci/oscar_check.sh            (VERBOSE=1: also every ladder run)
# The one stage still running (2026-12-03): the component ladders, LADDER_A/_M/_S (ladder/README.md). Finished, one line:
# the final 20-word and five-word audio LSNNs and the Motor (I) readout refit (chip/motor1_soft_refit.sbatch).
# Earlier checks: git tags pre-cleanup-2026-12-01 and pre-cleanup-2026-12-03.
source "$(dirname "$0")/snnbci_env.sh" >/dev/null 2>&1
H=$SNNBCI_OSCAR_HOME; MD=$SNNBCI_OSCAR_MOTOR_DATA; REPO="$(cd "$(dirname "$0")" && pwd)"
Q=$(squeue -u "$USER" -h -r -o "%i|%j|%T|%M|%r" 2>/dev/null)
# array tasks of one job name by state
qcount() { echo "$Q" | awk -F'|' -v n="$1" '$2 == n {if ($3 == "RUNNING") r++; else if ($5 ~ /[Hh]eld/) h++; else p++}
                                     END {printf "%d running, %d queued, %d held", r, p, h}'; }
inq() { echo "$Q" | awk -F'|' -v n="$1" '$2 == n' | grep -q .; }
NEXT=()

# ---- ladders
echo "== ladders (released 2026-12-02)   audio: $(qcount LADDER_A); motor: $(qcount LADDER_M); speech: $(qcount LADDER_S)"
echo "$Q" | awk -F'|' '$2 ~ /^LADDER/ && $3 != "RUNNING" {print "   not running: " $1 " " $2 " " $3 " (" $5 ")"}' | head -8
LC=$(bash "$REPO/ladder/ladder_check.sh"); echo "$LC" | grep -v "^ *[0-9_]* *LADDER\|VERBOSE"
RQ=$(echo "$Q" | awk -F'|' '$2 ~ /^LADDER/ && $5 ~ /requeued held|JobHeldAdmin|launch failed/ {print $1}' | xargs)
[ -n "$RQ" ] && NEXT+=("Oscar: release the tasks Slurm requeued held after a node failure: scontrol release $RQ")
echo "$LC" | grep -q "== motor: 54 of 54 done" && [ ! -s "$REPO/ladder/results/ladder_scores_motor.csv" ] && ! inq LADDER_SCORE_M && \
  NEXT+=("Oscar: score the motor ladder (test splits are only here): cd ~/snn-bci && sbatch ladder/score_motor.sbatch")
echo "$LC" | grep -q "== audio: 18 of 18 done" && [ -s "$REPO/ladder/results/ladder_scores_motor.csv" ] && \
  NEXT+=("Mac (your Terminal): cd ~/Documents/GitHub/snn-bci && bash ladder/fetch_ladder.sh")

# ---- finished
f20=$(ls -d "$H"/scratch/audio_final20_{Neil,Gomez}/*/done 2>/dev/null | wc -l | xargs)
f5=$(ls -d "$H"/scratch/audio_five_{Neil,Gomez}/*/done 2>/dev/null | wc -l | xargs)
echo "== done: audio LSNN, 20-word ($f20 of 12) and five-word ($f5 of 6); Motor (I) readout refit"

echo
echo "== next"
if [ ${#NEXT[@]} -eq 0 ]; then echo "- nothing: check back later"; else for n in "${NEXT[@]}"; do echo "- $n"; done; fi
exit 0

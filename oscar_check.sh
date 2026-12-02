#!/bin/bash
# What is running on Oscar for the paper, in priority order, and the one next step. From anywhere on Oscar:
#   bash ~/snn-bci/oscar_check.sh            (VERBOSE=1: also every ladder run)
# Stages (2026-12-02):
#   1. five-word audio LSNN    AUDIO_FIVE_N/_G   scratch/audio_five_<M>/<run>/            (audio/speck/final20_submit.sh)
#   2. Motor (I) data rebuild  REBUILD_MUA8      snn_datasets/bmi/{indy,loco}/mua_8_group (after the scratch purge)
#   3. Motor (I) readout refit MOTOR1_REFIT      motor1_refit_soft/                        (chip/motor1_soft_refit.sbatch)
#   4. component ladders       LADDER_A/_M/_S    held until 1-3 are done                   (ladder/README.md)
# The final 20-word audio LSNN (AUDIO_F20) is finished: one line. Older checks: git tag pre-cleanup-2026-12-01.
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

# ---- 2. Motor (I) data rebuild
n_ok=0; n_tot=0
while read -r subj S k; do
  n_tot=$((n_tot + 1)); [ -n "$(ls "$MD/snn_datasets/bmi/$subj/mua_8_group/$S/train" 2>/dev/null)" ] && n_ok=$((n_ok + 1))
done < <(grep -v '^#' "$REPO/motor/speck_l1_factors_val_soft.txt" | awk '$1 == "indy" || $1 == "loco"')
jid=$(ls "$REPO"/motor/logs/REBUILD_MUA8_*_*.out 2>/dev/null | sed 's/.*REBUILD_MUA8_\([0-9]*\)_.*/\1/' | sort -n | tail -1)
LOGS=$(ls "$REPO"/motor/logs/REBUILD_MUA8_${jid}_*.out 2>/dev/null)                  # the newest job's logs only
fails=$([ -n "$LOGS" ] && grep -lE "Error|Traceback" $LOGS 2>/dev/null | wc -l | xargs || echo 0)
echo "== 2. Motor (I) data rebuild: $n_ok of $n_tot sessions have training data   $(qcount REBUILD_MUA8)$([ "${fails:-0}" != 0 ] && echo ", $fails logs with errors")"
[ "${fails:-0}" != 0 ] && echo "   first error (job $jid): $(grep -hE "Error" $LOGS | head -1 | cut -c1-100)"

# ---- 3. Motor (I) readout refit
n_fit=$(ls "$MD"/motor1_refit_soft/*_readout.npz 2>/dev/null | wc -l | xargs)
echo "== 3. Motor (I) readout refit: $n_fit of $n_tot sessions fitted   $(qcount MOTOR1_REFIT)"
if [ "$n_ok" -eq "$n_tot" ] && [ "$n_fit" -lt "$n_tot" ] && ! inq MOTOR1_REFIT; then
  NEXT+=("Oscar: cd ~/snn-bci && sbatch chip/motor1_soft_refit.sbatch      (the data is rebuilt)")
fi
[ "$n_fit" -eq "$n_tot" ] && [ "$n_tot" -gt 0 ] && \
  NEXT+=("Mac (your Terminal): rsync -a $SNNBCI_OSCAR_USER@ssh.ccv.brown.edu:$MD/motor1_refit_soft/ ~/Downloads/final_results/motor1_refit_soft/")

# ---- 4. ladders
echo "== 4. ladders (held until 1-3 are done)   audio: $(qcount LADDER_A); motor: $(qcount LADDER_M); speech: $(qcount LADDER_S)"
if [ "$n_ok" -eq "$n_tot" ] && [ "$five_done" -eq 6 ] && echo "$Q" | grep -q "LADDER.*[Hh]eld"; then
  NEXT+=("Oscar: release the ladders: scontrol release \$(squeue -u \$USER -h -n LADDER_A,LADDER_M,LADDER_S -o %A | sort -u | xargs)")
fi
[ "${VERBOSE:-0}" = 1 ] && bash "$REPO/ladder/ladder_check.sh"

# ---- finished
f20=$(ls -d "$H"/scratch/audio_final20_{Neil,Gomez}/*/done 2>/dev/null | wc -l | xargs)
echo "== done: final 20-word audio LSNN, $f20 of 12 finished"

echo
echo "== next"
if [ ${#NEXT[@]} -eq 0 ]; then echo "- nothing: check back later"; else for n in "${NEXT[@]}"; do echo "- $n"; done; fi
exit 0

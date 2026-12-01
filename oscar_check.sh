#!/bin/bash
# What is running on Oscar and what needs doing (2026-11-29). From anywhere on Oscar:  bash ~/snn-bci/oscar_check.sh
# Only the open work: audio round X (EXPLORATORY, audio/speck/runs_intel2.txt; RUNS_LIST=audio/speck/runs_intel.txt for round W). Finished rounds (motor soft reset,
# speech R2 / 23 / 24, Jenkins) were dropped from this script; their results are in ~/Downloads/oscar_job_log.md on
# the Mac and in this file's git history.
#
# Per run: state, time used (24 h limit), last epoch, best training r_valid against its base run (LS1 for the LSNN
# variants WL*, FS3 for the Speck variant WS3, WLT for round X; same seed). r_valid is only a progress signal: the decision is word
# identification on validation, computed on the Mac (intel_eval.sh).
source "$(dirname "$0")/snnbci_env.sh" >/dev/null 2>&1
RL=${RUNS_LIST:-audio/speck/runs_intel2.txt}                        # round X (round W: RUNS_LIST=audio/speck/runs_intel.txt)
LIST="$(dirname "$0")/$RL"; RND=$([[ $RL == *final20* ]] && echo "FINAL 20-word" || { [[ $RL == *intel2* ]] && echo X || echo W; })
TAG=$([[ $RL == *final20* ]] && echo audio_final20 || echo audio_intel)       # final set: RUNS_LIST=audio/speck/runs_final20_lsnn.txt
JOB=$([[ $RL == *final20* ]] && echo AUDIO_F20 || echo AUDIO_INTEL)
mapfile -t RUNS < <(grep -v '^[[:space:]]*\(#\|$\)' "$LIST" | cut -d'|' -f1 | xargs -n1)
# best r_valid of the base runs (snn-decoders/runs/audio_fine_<M>/{LS1_fine,FS3_soft_floor3}_s<seed>/train.log)
declare -A BASE=([Neil_LS1_1337]=0.685 [Neil_LS1_11]=0.671 [Neil_LS1_99]=0.696
                 [Gomez_LS1_1337]=0.709 [Gomez_LS1_11]=0.696 [Gomez_LS1_99]=0.697
                 [Neil_FS3_1337]=0.659 [Neil_FS3_11]=0.659 [Neil_FS3_99]=0.654
                 [Gomez_FS3_1337]=0.668 [Gomez_FS3_11]=0.691 [Gomez_FS3_99]=0.689
                 [Neil_WLT_1337]=0.702 [Neil_WLT_11]=0.700 [Neil_WLT_99]=0.700
                 [Gomez_WLT_1337]=0.734 [Gomez_WLT_11]=0.730 [Gomez_WLT_99]=0.733)

echo "== your jobs"
squeue -u "$USER" -h -o "%.20i %.12j %.2t %.10M %R" 2>/dev/null | head -40
echo
echo "== audio round $RND: state, time used | last epoch | best r_valid (base run's best)"
ended=0; declare -A NOTRUN=()
DROP=${DROP:-'^WLX[CW]_'}   # cancelled on purpose (2026-11-30: WLXC overfits; WLXW, width, dropped for lighter regularization): never resubmit
for m in Neil Gomez; do
  R=$SNNBCI_OSCAR_HOME/scratch/${TAG}_$m
  declare -A Q=()
  # a waiting array is one squeue line with a range of tasks ("5,7-8,10" or "[5,7-8,10]%4"): expand it
  while read -r task t st; do
    task=${task%%\%*}; task=${task#[}; task=${task%]}
    IFS=, read -ra parts <<< "$task"
    for p in "${parts[@]}"; do
      if [[ $p == *-* ]]; then for k in $(seq "${p%-*}" "${p#*-}"); do Q[$k]="$st $t"; done
      else Q[$p]="$st $t"; fi
    done
  done < <(squeue -u "$USER" -h -r -n "${JOB}_${m:0:1}" -o "%K %M %T" 2>/dev/null)
  echo "$m"
  for i in "${!RUNS[@]}"; do
    n=${RUNS[$i]}; d="$R/$n"; seed=${n##*_s}
    base=$([[ $n == WS* ]] && echo FS3 || { [[ $n == WLX* ]] && echo WLT || echo LS1; }); b=${BASE[${m}_${base}_${seed}]}
    [[ $n == F20* ]] && b=""                                  # new cohort: no earlier run to compare against
    if [[ $n =~ $DROP ]] && [ ! -f "$d/done" ] && [ -z "${Q[$i]}" ]; then state="dropped (cancelled)"
    elif [ -f "$d/done" ]; then state="done"
    elif [ -n "${Q[$i]}" ]; then state=$(echo "${Q[$i]}" | awk '{print tolower($1)", "$2}')
    elif [ -f "$d/best.pt" ]; then state="STOPPED (best.pt kept)"; ended=$((ended + 1))
    else state="NOT RUN"; NOTRUN[$m]+="${NOTRUN[$m]:+,}$i"; fi
    ep=$(grep "^epoch" "$d/train.log" 2>/dev/null | tail -1 | awk '{print $2}')
    best=$(grep -o "r_valid [0-9.]*" "$d/train.log" 2>/dev/null | awk '{print $2}' | sort -n | tail -1)
    err=$(grep -E "Error|Traceback|Killed" "$d/train.log" 2>/dev/null | tail -1 | cut -c1-70)
    flag=""; [ -n "$best" ] && [ -n "$b" ] && flag=$(awk -v x="$best" -v y="$b" 'BEGIN{print (x > y ? ", above" : ", below")}')
    printf "  %-24s %-24s epoch %-9s best %-6s (base %s%s)%s\n" "$n" "$state" "${ep:--}" "${best:--}" "$b" "$flag" \
      "${err:+  !! $err}"
  done
  unset Q
done
echo
echo "== what to do"
if squeue -u "$USER" -h -n ${JOB}_N,${JOB}_G 2>/dev/null | grep -q .; then
  echo "- Round $RND is still running: nothing to do, check back later. Runs stopped by their time limit keep their"
  echo "  best.pt and are scored with PARTIAL=1."
else
  echo "- Round $RND has nothing left in the queue. On the Mac, in your own Terminal:"
  echo "    cd ~/Documents/GitHub/snn-bci && PARTIAL=1 RUNS_LIST=$RL bash audio/speck/intel_eval.sh"
fi
for m in "${!NOTRUN[@]}"; do
  echo "- $m: run(s) ${NOTRUN[$m]} never started or failed at once (see '!!'). After fixing the cause:"
  echo "    cd ~/snn-bci && RUNS_LIST=$RL ARRAY=${NOTRUN[$m]} MONKEYS=$m bash audio/speck/submit_intel.sh  (width runs: CPUS=8 TIME=72:00:00)"
done
[ "$ended" -gt 0 ] && echo "- $ended run(s) stopped without 'done' (time limit, unless a '!!' line says otherwise): no action needed."
exit 0

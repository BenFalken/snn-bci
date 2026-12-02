#!/bin/bash
# How the FINAL audio LSNN runs are doing on Oscar (audio/speck/runs_final20_lsnn.txt, submitted 2026-12-01 by
# audio/speck/final20_submit.sh; jobs AUDIO_F20_N / AUDIO_F20_G). From anywhere on Oscar:  bash ~/snn-bci/oscar_check.sh
# The five-word task (AUDIO_FIVE_N / _G):  TAG=five bash ~/snn-bci/oscar_check.sh
#
# Per run: state (with time used against the 72 h limit), last epoch, best training r_valid and the epoch it came from,
# epochs since then (training stops on the full objective after 10 without improvement, so the best epoch can lag
# r_valid's), and any error. r_valid is a progress signal only: the arm is chosen on validation word ID, computed on the
# Mac by audio/speck/final20_eval.sh. Earlier rounds' checks: git tag pre-cleanup-2026-12-01.
source "$(dirname "$0")/snnbci_env.sh" >/dev/null 2>&1
LIST="$(dirname "$0")/audio/speck/runs_final20_lsnn.txt"
RUNS=($(grep -v '^[[:space:]]*\(#\|$\)' "$LIST" | cut -d'|' -f1 | xargs))
LIMIT_H=72
TAG=${TAG:-final20}                       # TAG=five: the five-word task (AUDIO_FIVE_N / AUDIO_FIVE_G)
J=AUDIO_F20; [ "$TAG" = final20 ] || J=AUDIO_$(echo "$TAG" | tr a-z A-Z)

echo "== your jobs"
squeue -u "$USER" -h -o "%.20i %.12j %.2t %.10M %.10l %R" 2>/dev/null | head -40
echo
echo "== final audio LSNN (F20S: WLT + stopping on the full objective; F20RS: + lighter regularization)"
printf "  %-12s %-22s %-11s %-18s %s\n" run state epoch "best r_valid (ep)" "since best"
notrun=(); failed=0; stopped=0; finished=0
for m in Neil Gomez; do
  R=$SNNBCI_OSCAR_HOME/scratch/audio_${TAG}_$m
  # queue state per array index, one "index state time" line each (a waiting array is one squeue line with a range)
  Q=$(squeue -u "$USER" -h -r -n "${J}_${m:0:1}" -o "%K %T %M" 2>/dev/null | while read -r task st t; do
        task=${task%%\%*}; task=${task#[}; task=${task%]}
        for p in $(echo "$task" | tr ',' ' '); do
          if [[ $p == *-* ]]; then for k in $(seq "${p%-*}" "${p#*-}"); do echo "$k $st $t"; done; else echo "$p $st $t"; fi
        done
      done)
  echo "$m"
  for i in "${!RUNS[@]}"; do
    n=${RUNS[$i]}; d="$R/$n"; log="$d/train.log"
    if [ -f "$d/done" ]; then
      state="done"; finished=$((finished + 1))
      grep -q "early stop" "$log" 2>/dev/null && state="done (early stop)"
    elif q=$(echo "$Q" | awk -v i="$i" '$1 == i {print tolower($2)", "$3; exit}') && [ -n "$q" ]; then state=$q
    elif [ -f "$d/best.pt" ]; then state="STOPPED (time limit?)"; stopped=$((stopped + 1))
    else state="NOT RUN"; notrun+=("$m:$i"); fi
    ep=$(grep "^epoch" "$log" 2>/dev/null | tail -1 | awk '{print $2}' | cut -d/ -f1)
    best=$(grep "^epoch" "$log" 2>/dev/null | awk '{for (k = 1; k <= NF; k++) if ($k == "r_valid") print $(k + 1), $2}' \
           | sort -n | tail -1)
    bep=$(echo "$best" | awk '{print $2}' | cut -d/ -f1); since=""
    [ -n "$ep" ] && [ -n "$bep" ] && since=$((ep - bep))
    err=$(grep -E "Error|Traceback|Killed|CANCELLED|DUE TO TIME" "$log" 2>/dev/null | tail -1 | cut -c1-60)
    [ -n "$err" ] && failed=$((failed + 1))
    printf "  %-12s %-22s %-11s %-18s %s%s\n" "$n" "$state" "${ep:--}" \
        "$( [ -n "$best" ] && echo "$(echo "$best" | awk '{print $1}') ($bep)" || echo -)" "${since:--}" "${err:+   !! $err}"
  done
done
echo
echo "== what to do"
total=$((2 * ${#RUNS[@]}))
if squeue -u "$USER" -h -n ${J}_N,${J}_G 2>/dev/null | grep -q .; then
  echo "- Still running ($finished of $total finished). Nothing to do; check back later. An early look on the Mac (your"
  echo "  own Terminal, for Duo), then scoring here in the session:"
  echo "    cd ~/Documents/GitHub/snn-bci && $( [ "$TAG" = final20 ] || echo "TAG=$TAG ")FETCH_ONLY=1 bash audio/speck/final20_eval.sh"
else
  echo "- Nothing left in the queue ($finished of $total finished). On the Mac, in your own Terminal:"
  echo "    cd ~/Documents/GitHub/snn-bci && $( [ "$TAG" = final20 ] || echo "TAG=$TAG ")FETCH_ONLY=1 bash audio/speck/final20_eval.sh"
  echo "  then score (PARTIAL=1 includes runs stopped by the time limit; their best.pt is kept):"
  echo "    $( [ "$TAG" = final20 ] || echo "TAG=$TAG ")PARTIAL=1 FETCH=0 bash audio/speck/final20_eval.sh"
fi
[ "$stopped" -gt 0 ] && echo "- $stopped run(s) stopped without 'done' (the ${LIMIT_H} h limit, unless '!!' says otherwise): best.pt is kept."
for m in Neil Gomez; do
  idx=$(for x in "${notrun[@]}"; do [ "${x%%:*}" = "$m" ] && echo "${x#*:}"; done | paste -sd, -)
  [ -z "$idx" ] && continue
  echo "- $m: run(s) $idx never started or failed at once (see '!!'). After fixing the cause:"
  echo "    cd ~/snn-bci && TAG=$TAG ARRAY=$idx MONKEYS=$m bash audio/speck/final20_submit.sh"
done
[ "$failed" -gt 0 ] && echo "- $failed run(s) show an error line ('!!'): see audio/speck/logs/AUDIO_FINAL_<job>_<task>.out"
exit 0

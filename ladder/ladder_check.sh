#!/bin/bash
# Progress of the component ladder on Oscar:  bash ~/snn-bci/ladder/ladder_check.sh
# Per run: done / running / waiting / not started, last epoch and the best validation score so far (motor: rmse,
# audio: r_valid, speech: from its log). Fetch and summarize on the Mac when all are done (ladder/README.md).
source "$(dirname "$0")/../snnbci_env.sh" >/dev/null 2>&1
D="$(dirname "$0")"
squeue -u "$USER" -h -o "%.18i %.10j %.2t %.10M %R" 2>/dev/null | grep -E "LADDER|SNN_RUN" | head -20
for exp in motor audio; do
  R=$SNNBCI_OSCAR_HOME/scratch/ladder_$exp; done_n=0; run_n=0; total=0; lines=""
  for n in $(grep -v '^[[:space:]]*\(#\|$\)' "$D/runs_$exp.txt" | cut -d'|' -f1 | xargs); do
    total=$((total + 1)); d="$R/$n"
    if [ -f "$d/done" ]; then st=done; done_n=$((done_n + 1))
    elif [ -f "$d/train.log" ]; then st=started; run_n=$((run_n + 1))
    else st="-"; fi
    ep=$(grep "^epoch" "$d/train.log" 2>/dev/null | tail -1 | awk '{print $2}')
    key=$([ $exp = motor ] && echo rmse_valid || echo r_valid)
    best=$(grep -o "$key [0-9.]*" "$d/train.log" 2>/dev/null | awk '{print $2}' | sort -n | { [ $exp = motor ] && head -1 || tail -1; })
    err=$(grep -E "Error|Traceback|Killed" "$d/train.log" 2>/dev/null | tail -1 | cut -c1-50)
    lines+=$(printf "  %-34s %-8s %-10s %-8s %s" "$n" "$st" "${ep:--}" "${best:--}" "${err:+!! $err}")$'\n'
  done
  echo "== $exp: $done_n of $total done, $run_n started"
  [ "${VERBOSE:-0}" = 1 ] || [ "$run_n" -gt 0 ] && printf "%s" "$lines" | grep -v "  -  *-" | grep -v " done " | head -30
done
echo "== speech"
S=$SNNBCI_OSCAR_SCRATCH/derived/snns/ladder_speech
for d in "$S"/*/; do
  [ -d "$d" ] || continue
  printf "  %-24s %s\n" "$(basename "$d")" "$(ls "$d"/final_model_*.pth >/dev/null 2>&1 && echo done || echo "running ($(ls "$d"/checkpoint_*epoch*.pth 2>/dev/null | wc -l) checkpoints)")"
done
echo "(VERBOSE=1 lists every run)"

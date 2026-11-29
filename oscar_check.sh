#!/bin/bash
# Status of the open Oscar runs (2026-11-26), from anywhere on Oscar:  bash ~/snn-bci/oscar_check.sh
#   queue        your jobs, and the state of every task of the motor soft-reset arrays and speech R2
#   motor        speck_delay_soft (soft reset, floor -3) against the final hard-reset Speck SNN (speck_delay), per
#                subject: sessions finished, and the mean best VALIDATION loss of the sessions both have finished
#                (training's software network; the decision also needs the chip model). Test loss is not shown.
#   speech R2    host-loop feedback + soft reset: its last epoch, beside S3 at the same epoch
source "$(dirname "$0")/snnbci_env.sh" >/dev/null 2>&1
MOTOR=${MOTOR_JOBS:-"9644507 9644508 9644509"}; R2=${R2_JOB:-9583732_5}
D="${DATA_ROOT:-$SNNBCI_OSCAR_MOTOR_DATA}/snn_checkpoints"
echo "== queue"; squeue -u "$USER" -o "%.18i %.9P %.10j %.2t %.10M %R" 2>/dev/null
for j in $MOTOR; do
  sacct -j "$j" -X -n -o State 2>/dev/null | sort | uniq -c | awk -v j="$j" 'BEGIN{printf "array %s:", j} {printf " %s %s", $1, $2} END{print ""}'
done
echo; echo "== motor: soft reset + floor -3 vs hard reset (best validation loss, lower is better)"
for s in bmi/indy bmi/loco hkm/jenkins_m1; do
  python3 - "$D/$s" <<'PY'
import sys, glob, os, re
root = sys.argv[1]
def best(d):
    out = {}
    for f in glob.glob(f"{root}/{d}/*/summary_*.txt"):
        m = re.search(r"Best val loss: ([0-9.]+)", open(f).read())
        if m: out[os.path.basename(os.path.dirname(f))] = float(m.group(1))
    return out
h, s = best("per_session_delay_binarized_val"), best("per_session_delay_soft_binarized_val")
both = sorted(set(h) & set(s))
name = root.rstrip("/").split("/")[-1]
line = f"{name:11s} soft finished {len(s):2d} of {len(h):2d}"
if both:
    import statistics as st
    d = [s[k] - h[k] for k in both]
    line += (f" | {len(both)} paired: soft {st.mean(s[k] for k in both):.2f} vs hard {st.mean(h[k] for k in both):.2f}"
             f" (soft lower in {sum(x < 0 for x in d)} of {len(d)})")
print(line)
PY
done
echo; echo "== speech R2 (feedback + soft reset) vs S3, test PER at the same epoch (training's metric)"
L=~/snn-bci/speech/scripts/snn_logs
per() { grep "^Epoch" "$1" 2>/dev/null | awk '{for(i=1;i<NF;i++) if($i=="PER") print $(i+1)}'; }
n=$(per "$L/SNN_RUN_$R2.out" | wc -l)
if [ "$n" -gt 0 ]; then
  echo "R2 epoch $n: PER $(per "$L/SNN_RUN_$R2.out" | tail -1) | S3 at epoch $n: $(per "$L/SNN_RUN_9583732_2.out" | sed -n "${n}p") (S3 final 0.3927)"
else
  echo "R2: no epochs yet"
fi
echo; echo "== speech round 23 (graded input) vs S3, test PER at the same epoch (bar: below ~0.385 at the end)"
for t in 0 1 2 3 4 5 6; do
  name=$(echo "C3 counts0-3|C2 counts0-2|OO onset/offset|CU uncapped|FL continuous (software only)|OF1 offset 0-6|OF05 offset 0-12" | cut -d'|' -f$((t + 1)))
  f="$L/SNN_RUN_${R23_JOB:-9650136}_$t.out"
  [ "$t" = 0 ] && f="$L/SNN_RUN_${R23_C3_JOB:-9669505}_0.out"     # C3 resubmitted off gpu3101 (5-10x slow there)
  [ "$t" = 3 ] && f=$(ls -t $(grep -l "speck_r23/CU_uncapped" "$L"/SNN_RUN_*_3.out 2>/dev/null) 2>/dev/null | head -1)   # CU, its own job
  [ "$t" = 4 ] && f=$(ls -t $(grep -l "speck_r23/FL_continuous" "$L"/SNN_RUN_*_4.out 2>/dev/null) 2>/dev/null | head -1)   # FL, its own job
  [ "$t" = 5 ] && f=$(ls -t $(grep -l "speck_r23/OF1_offset_step1" "$L"/SNN_RUN_*_5.out 2>/dev/null) 2>/dev/null | head -1)
  [ "$t" = 6 ] && f=$(ls -t $(grep -l "speck_r23/OF05_offset_step05" "$L"/SNN_RUN_*_6.out 2>/dev/null) 2>/dev/null | head -1)
  [ -n "$f" ] || f=/dev/null
  n=$(per "$f" | wc -l)
  if [ "$n" -gt 0 ]; then
    sec=$(grep -o "Epoch [0-9]*/96 ([0-9.]*s)" "$f" | tail -1 | grep -o "([0-9.]*" | tr -d '(')
    echo "$name: epoch $n PER $(per "$f" | tail -1) (${sec}s/epoch; S3 ~305) | S3 at epoch $n: $(per "$L/SNN_RUN_9583732_2.out" | sed -n "${n}p")"
  else
    echo "$name: no epochs yet"
  fi
done
echo; echo "== speech round 24 (thermometer input) vs S3 and FL, test PER at the same epoch (FL final 0.3452)"
FLF=$(ls -t $(grep -l "speck_r23/FL_continuous" "$L"/SNN_RUN_*_4.out 2>/dev/null) 2>/dev/null | head -1)
for r in "TH01_thermo_0_1|TH01 thermometer z>=0,1" "TH0515_thermo_05_15|TH0515 thermometer z>=0.5,1.5" "LT0_binary_z0|LT0 binary z>=0"; do
  run=${r%%|*}; name=${r#*|}
  f=$(ls -t $(grep -l "speck_r24/$run" "$L"/SNN_RUN_*.out 2>/dev/null) 2>/dev/null | head -1)
  [ -n "$f" ] || { echo "$name: not submitted / no log"; continue; }
  n=$(per "$f" | wc -l)
  if [ "$n" -gt 0 ]; then
    sec=$(grep -o "Epoch [0-9]*/96 ([0-9.]*s)" "$f" | tail -1 | grep -o "([0-9.]*" | tr -d '(')
    echo "$name: epoch $n PER $(per "$f" | tail -1) (${sec}s/epoch) | S3 at $n: $(per "$L/SNN_RUN_9583732_2.out" | sed -n "${n}p") | FL at $n: $(per "${FLF:-/dev/null}" | sed -n "${n}p")"
  else
    echo "$name: no epochs yet"
  fi
done
echo; echo "== audio round W (EXPLORATORY; runs_intel.txt): slurm state, then per run: done / last epoch / last error"
for m in Neil Gomez; do
  sacct -n -X --name "AUDIO_INTEL_${m:0:1}" -S now-7days -o State 2>/dev/null | sort | uniq -c \
    | awk -v m="$m" 'BEGIN{printf "%s slurm:", m} {printf " %s %s", $1, $2} END{print ""}'
  R=$SNNBCI_OSCAR_HOME/scratch/audio_intel_$m
  [ -d "$R" ] || { echo "  no $R"; continue; }
  for d in "$R"/*/; do
    n=$(basename "$d"); f="$d/train.log"
    if [ -f "$d/done" ]; then s="done"; else s="running/failed"; fi
    e=$(grep "^epoch" "$f" 2>/dev/null | tail -1 | cut -c1-95)
    err=$(grep -iE "error|Traceback|Killed" "$f" 2>/dev/null | tail -1 | cut -c1-95)
    echo "  $n: $s | ${e:-no epochs} ${err:+| $err}"
  done
done
ls -t ~/snn-bci/audio/speck/logs/AUDIO_FINAL_975*_*.out 2>/dev/null | head -1 | xargs -r tail -3 | sed 's/^/  newest .out: /'

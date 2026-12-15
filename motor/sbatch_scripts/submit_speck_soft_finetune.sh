#!/bin/bash
# EXPLORATORY (2026-12-15): resubmits only the fine-tuning stage of submit_speck_soft_pretrain.sh, one Slurm job per
# session instead of one array with --dependency=aftercorr (whose tasks never started: the first round's fine-tune
# arrays 10578420/22/24 lost every task whose pretraining had finished). From sbatch_scripts/:
#   bash submit_speck_soft_finetune.sh [subject:pretrain_job ...]
#        default: indy:10578419 loco:10578421 jenkins_m1:10578423
# Per session: pretraining finished (final_model_*.pth present) -> fine-tune now; otherwise -> after that session's
# pretraining task succeeds (--dependency=afterok:<pretrain_job>_<i>). Sessions already fine-tuned are skipped by the
# sbatch script itself; a partly fine-tuned one resumes. Cancel the old fine-tune arrays first:
#   scancel 10578420 10578422 10578424
source "$(cd "$(dirname "$0")" && pwd)/../../snnbci_env.sh"
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p snn_logs
VAL_FRAC=${VAL_FRAC:-0.1}
DATA_ROOT="${DATA_ROOT:-$SNNBCI_OSCAR_MOTOR_DATA}"
PAIRS=("$@"); [ ${#PAIRS[@]} -eq 0 ] && PAIRS=(indy:10578419 loco:10578421 jenkins_m1:10578423)
for P in "${PAIRS[@]}"; do
    SUBJ=${P%%:*}; PRE=${P#*:}
    EXP=bmi; SUB=mua_8_group; TIME=()
    [ "$SUBJ" = jenkins_m1 ] && { EXP=hkm; SUB=mua; TIME=(--time=48:00:00); }
    mapfile -t S < <(find "$DATA_ROOT/snn_datasets/$EXP/$SUBJ/$SUB" -mindepth 1 -maxdepth 1 -type d | sort)
    NOW=(); LATER=()
    for i in "${!S[@]}"; do
        SID=$(basename "${S[$i]}")
        DEP=()
        if ! ls "$DATA_ROOT/snn_checkpoints/$EXP/$SUBJ/speckdelaysoft_loso_pretrained_binarized/$SID"/final_model_*.pth >/dev/null 2>&1; then
            DEP=(--dependency=afterok:${PRE}_${i}); LATER+=($i)
        else
            NOW+=($i)
        fi
        J=$(sbatch --parsable --array=$i "${TIME[@]}" "${DEP[@]}" \
            --export=ALL,EXPERIMENT=$EXP,SUBJECT=$SUBJ,MODEL=speck_delay_soft,LOSO=1,VAL_FRAC=$VAL_FRAC,DATA_ROOT=$DATA_ROOT \
            run_snn_pooled_finetune_array.sbatch)
        JOBS+=("$SUBJ:$i=$J")
    done
    echo "$SUBJ: fine-tune now ${NOW[*]:-none}; after pretraining ${LATER[*]:-none}"
done
echo "jobs: ${JOBS[*]}"

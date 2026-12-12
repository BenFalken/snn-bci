#!/bin/bash
# EXPLORATORY (2026-12-11): the final motor Speck SNN (speck_delay_soft: soft reset, membrane floor -3) at twice the width,
# 256-512-512 (speck_delay_soft_wide, about 4x the weights; does not map onto Speck2f). Otherwise exactly as the final one,
# trained per session with the same validation split, from sbatch_scripts/ (then sbatch ../relax_motor_score.sbatch):
#   bash submit_speck_soft_wide.sh [subject ...]        default: indy loco jenkins_m1
# -> snn_checkpoints/<exp>/<subject>/per_session_delay_soft_wide_binarized_val/<session>/ ; nothing existing is touched.
source "$(cd "$(dirname "$0")" && pwd)/../../snnbci_env.sh"
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p snn_logs
VAL_FRAC=${VAL_FRAC:-0.1}
DATA_ROOT="${DATA_ROOT:-$SNNBCI_OSCAR_MOTOR_DATA}"
SUBJECTS=("$@"); [ ${#SUBJECTS[@]} -eq 0 ] && SUBJECTS=(indy loco jenkins_m1)
for SUBJ in "${SUBJECTS[@]}"; do
    EXP=bmi; SUB=mua_8_group
    [ "$SUBJ" = jenkins_m1 ] && { EXP=hkm; SUB=mua; }
    N=$(find "$DATA_ROOT/snn_datasets/$EXP/$SUBJ/$SUB" -mindepth 1 -maxdepth 1 -type d | wc -l)
    [ "$N" -gt 0 ] || { echo "ERROR: no sessions under $DATA_ROOT/snn_datasets/$EXP/$SUBJ/$SUB" >&2; exit 1; }
    S=$(sbatch --parsable --array=0-$((N - 1)) \
        --export=ALL,EXPERIMENT=$EXP,SUBJECT=$SUBJ,SPECK_MODEL=speck_delay_soft_wide,VAL_FRAC=$VAL_FRAC,DATA_ROOT=$DATA_ROOT \
        run_snn_per_session_array.sbatch)
    echo "$SUBJ ($N sessions): wide Speck SNN (exploratory) job $S"
done

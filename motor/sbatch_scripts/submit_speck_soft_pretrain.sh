#!/bin/bash
# EXPLORATORY (2026-12-14): the final motor Speck SNN (speck_delay_soft: 128-256-256, soft reset, floor -3, delays
# 0/40/100/200 ms) pretrained leave-one-session-out and then fine-tuned per session, as the final LSNN. The hard-reset
# pilot (submit_speck_pretrain.sh, 2026-11-20) was stopped after 19 sessions at -1 to -2% validation loss; this asks
# the same of the final recipe. From sbatch_scripts/:
#   bash submit_speck_soft_pretrain.sh [subject ...]        default: indy loco jenkins_m1
# Per subject:
#   1. pretrain on every session but one (array task i leaves session i out)
#        -> snn_checkpoints/<exp>/<subj>/speckdelaysoft_loso_pretrained_binarized/<session>/
#   2. fine-tune on that session, checkpoint chosen on a validation split (VAL_FRAC, default 0.1, as the final), each
#      task starting when its pretraining succeeds
#        -> .../speckdelaysoft_loso_finetuned_binarized_val/<session>/
# At most MAX_RUN (default 10) tasks of each array run at once, so the pretraining does not hold the per-user memory
# quota as the pilot did. Monkey J's stages get 48 h; both resume from their last checkpoint if resubmitted. Nothing
# existing is touched. Then score in software: sbatch --export=ALL,VARIANT=pretrain motor/relax_motor_score.sbatch
source "$(cd "$(dirname "$0")" && pwd)/../../snnbci_env.sh"
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p snn_logs
VAL_FRAC=${VAL_FRAC:-0.1}
MAX_RUN=${MAX_RUN:-10}
DATA_ROOT="${DATA_ROOT:-$SNNBCI_OSCAR_MOTOR_DATA}"
SUBJECTS=("$@"); [ ${#SUBJECTS[@]} -eq 0 ] && SUBJECTS=(indy loco jenkins_m1)
for SUBJ in "${SUBJECTS[@]}"; do
    EXP=bmi; SUB=mua_8_group; TIME=()
    [ "$SUBJ" = jenkins_m1 ] && { EXP=hkm; SUB=mua; TIME=(--time=48:00:00); }
    N=$(find "$DATA_ROOT/snn_datasets/$EXP/$SUBJ/$SUB" -mindepth 1 -maxdepth 1 -type d | wc -l)
    [ "$N" -gt 1 ] || { echo "ERROR: leave-one-session-out needs 2+ sessions under $DATA_ROOT/snn_datasets/$EXP/$SUBJ/$SUB" >&2; exit 1; }
    PRE=$(sbatch --parsable --array=0-$((N - 1))%$MAX_RUN \
        --export=ALL,EXPERIMENT=$EXP,SUBJECT=$SUBJ,MODEL=speck_delay_soft,LOSO=1,DATA_ROOT=$DATA_ROOT \
        run_snn_pooled_pretrain.sbatch)
    FT=$(sbatch --parsable --array=0-$((N - 1))%$MAX_RUN "${TIME[@]}" --dependency=aftercorr:$PRE \
        --export=ALL,EXPERIMENT=$EXP,SUBJECT=$SUBJ,MODEL=speck_delay_soft,LOSO=1,VAL_FRAC=$VAL_FRAC,DATA_ROOT=$DATA_ROOT \
        run_snn_pooled_finetune_array.sbatch)
    echo "$SUBJ ($N sessions): pretrain job $PRE, fine-tune job $FT"
done

#!/bin/bash
#SBATCH -J REBUILD_MUA8
#SBATCH --time=1:00:00
#SBATCH --mem=16G
#SBATCH -c 1
#SBATCH --array=0-44%15
#SBATCH -o motor/logs/REBUILD_MUA8_%A_%a.out
#
# Rebuilds the Motor (I) SNN datasets (snn_datasets/bmi/<subject>/mua_8_group/<session>/{train,test}/*.pkl) that the
# final motor networks were trained on, after Oscar's scratch purge emptied them (2026-12-02; the loso_pools are
# symlinks into them, so they broke too). Exactly the pipeline's own step (single_subject_pipeline.py,
# combine_snn_dataset): the session's surviving dataset/bmi/<subject>/mua/<session>_snn.h5, groups of 8 windows, the
# last 10% as test, the train remainder dropped. One array task per Motor (I) session (motor/speck_l1_factors_val_soft.txt).
#   sbatch motor/sbatch_scripts/rebuild_mua8.sbatch          (from the repository root)
# Each task prints its test file's md5, to compare with the copies on the Mac.
source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)/../..}/snnbci_env.sh"
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p motor/logs
source ~/miniconda3/etc/profile.d/conda.sh && conda activate snn_speck      # the motor pipeline's environment
DR="$SNNBCI_OSCAR_MOTOR_DATA"
line=$(grep -v '^#' motor/speck_l1_factors_val_soft.txt | awk '$1 == "indy" || $1 == "loco"' | sed -n "$(( ${SLURM_ARRAY_TASK_ID:-0} + 1 ))p")
read -r subj S k <<< "$line"
[ -n "$S" ] || { echo "no session for task ${SLURM_ARRAY_TASK_ID}"; exit 0; }
H="$DR/dataset/bmi/$subj/mua/${S}_snn.h5"
O="$DR/snn_datasets/bmi/$subj/mua_8_group"
[ -f "$H" ] || { echo "missing source $H"; exit 1; }
if [ -n "$(ls "$O/$S/train" 2>/dev/null)" ]; then echo "[skip] $S already has training trials"; exit 0; fi
python motor/preprocessing_training/combine_snn_dataset.py --h5-path "$H" --session-id "$S" --group-size 8 \
    --test-frac 0.1 --output-dir "$O" --discard-train-remainder
echo "$S train $(ls "$O/$S/train" | wc -l) test $(ls "$O/$S/test" | wc -l) test-md5 $(md5sum "$O/$S/test/0.pkl" | cut -d' ' -f1)"

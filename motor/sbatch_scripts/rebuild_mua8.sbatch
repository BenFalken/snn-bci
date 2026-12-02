#!/bin/bash
#SBATCH -J REBUILD_MUA8
#SBATCH --time=8:00:00
#SBATCH --mem=24G
#SBATCH -c 1
#SBATCH --array=0-44%15
#SBATCH -o motor/logs/REBUILD_MUA8_%A_%a.out
#
# Rebuilds the Motor (I) SNN datasets (snn_datasets/bmi/<subject>/mua_8_group/<session>/{train,test}/*.pkl) that the
# final motor networks were trained on, after Oscar's scratch purge emptied them and their intermediate
# dataset/bmi/<subject>/mua/<session>_snn.h5 (2026-12-02; the loso_pools are symlinks into them, so they broke too).
# With the pipeline's own entry point, which rebuilds only what is missing, with the original settings:
#   single_subject_pipeline.py --raw_stem <session> --datasets_only
#   (raw .mat [downloaded from Zenodo record 3854034 if missing] -> processed .h5 [kept if present] -> ANN dataset [kept] -> <session>_snn.h5 -> mua_8_group, groups of 8
#    windows, the last 10% as test, the train remainder dropped)
# One array task per Motor (I) session (motor/speck_l1_factors_val_soft.txt: indy, loco):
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
O="$DR/snn_datasets/bmi/$subj/mua_8_group"
if [ -n "$(ls "$O/$S/train" 2>/dev/null)" ]; then echo "[skip] $S already has training trials"; exit 0; fi
export BMI_DATA_ROOT="$DR" OMP_NUM_THREADS=1
python motor/preprocessing_training/single_subject_pipeline.py --raw_stem "$S" --datasets_only
echo "$S train $(ls "$O/$S/train" | wc -l) test $(ls "$O/$S/test" | wc -l) test-md5 $(md5sum "$O/$S/test/0.pkl" | cut -d' ' -f1)"

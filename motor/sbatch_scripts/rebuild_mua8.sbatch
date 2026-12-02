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
# With the pipeline's own data steps and arguments (single_subject_pipeline.py: download_raw_data, process_raw_data,
# build_snn_dataset, build_combined_snn_dataset), called directly because its entry point imports the decoders'
# TensorFlow, which the snn_speck environment lacks:
#   raw .mat (Zenodo record 3854034) -> process_data.py -> make_snn_dataset.py (256 ms windows, no overlap)
#   -> combine_snn_dataset.py (groups of 8 windows, the last 10% as test, the train remainder dropped)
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
export OMP_NUM_THREADS=1
P=motor/preprocessing_training
RAW="$DR/raw/bmi/$subj/$S.mat"; PROC="$DR/processed/bmi/$subj/mua/$S.h5"; SNN="$DR/dataset/bmi/$subj/mua/${S}_snn.h5"
mkdir -p "$(dirname "$RAW")" "$(dirname "$PROC")" "$(dirname "$SNN")"
if [ ! -s "$RAW" ]; then
  curl -fsSL --retry 4 --retry-delay 30 -o "$RAW.part" "https://zenodo.org/record/3854034/files/$S.mat" && mv "$RAW.part" "$RAW"
fi
echo "raw $(du -h "$RAW" | cut -f1)"
[ -s "$PROC" ] || python $P/process_data.py --input_filepath "$RAW" --output_filepath "$PROC"
[ -s "$SNN" ] || python $P/make_snn_dataset.py --input_filepath "$PROC" --output_filepath "$SNN" --feature mua \
    --wdw_time 0.256 --ol_time 0.0
rm -rf "$O/$S"
python $P/combine_snn_dataset.py --h5-path "$SNN" --session-id "$S" --group-size 8 --test-frac 0.1 --output-dir "$O" \
    --discard-train-remainder
echo "$S train $(ls "$O/$S/train" | wc -l) test $(ls "$O/$S/test" | wc -l) test-md5 $(md5sum "$O/$S/test/0.pkl" | cut -d' ' -f1)"

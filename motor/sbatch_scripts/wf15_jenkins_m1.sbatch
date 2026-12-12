#!/bin/bash
#SBATCH --job-name=wf15_jenkins_m1
#SBATCH --output=hkm_logs/%x_%A_%a.out
#SBATCH --error=hkm_logs/%x_%A_%a.out
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=4:00:00
#SBATCH --array=0-3
#
# FIX (2026-12-12): Motor (II)'s Wiener filter at 15 taps, as Motor (I) and the reference paper. It had 8 taps, a
# holdover from the 192-channel Jenkins set, where 15 exhausted memory; jenkins_m1 has 96 channels. Same call as
# single_subject_pipeline.py's process_nwb_session (eval_wf_decoder.py, test_frac 0.1, the dataset's n_train, l2 1.0),
# with --timesteps 15, into NEW folders (the 8-tap models stay where they are):
#   models   $DATA_ROOT/results/model_cache_wf15/hkm/jenkins_m1/<session>/mua/wf_{model,scaler,config}.*
#   results  $DATA_ROOT/results/hkm/jenkins_m1/decoder_wf15/<session>_mua_binning_wf.h5
# From this directory:   mkdir -p hkm_logs && sbatch wf15_jenkins_m1.sbatch
source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}/../../snnbci_env.sh"   # paths.yaml -> $SNNBCI_*
set -eo pipefail
deactivate 2>/dev/null || true
source "$HOME/ann-env/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
DATA_ROOT="${DATA_ROOT:-$SNNBCI_OSCAR_MOTOR_DATA}"
mapfile -t H5 < <(find "$DATA_ROOT/dataset/hkm/jenkins_m1/mua" -maxdepth 1 -name '*_binning.h5' | sort)
F="${H5[$SLURM_ARRAY_TASK_ID]}"; STEM="$(basename "$F" _binning.h5)"
NTRAIN=$(python -c "import h5py; print(int(h5py.File('$F','r').attrs['n_train']))")
MD="$DATA_ROOT/results/model_cache_wf15/hkm/jenkins_m1/$STEM/mua"; RD="$DATA_ROOT/results/hkm/jenkins_m1/decoder_wf15"
mkdir -p "$MD" "$RD"
echo "$STEM: n_train=$NTRAIN, 15 taps -> $MD"
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}/../preprocessing_training"
python -u eval_wf_decoder.py --input_filepath "$F" --output_filepath "$RD/${STEM}_mua_binning_wf.h5" --model_dir "$MD" \
    --test_frac 0.1 --feature mua --wdw_time 0.256 --step_ms 4.0 --min_train_size 0.45 --n_folds 0 \
    --n_train_override "$NTRAIN" --timesteps 15 --reg_type l2 --reg_alpha 1.0
python -c "import json; c=json.load(open('$MD/wf_config.json')); print('config:', c); assert c['timesteps'] == 15 and c['flattened_dim'] == 1440"

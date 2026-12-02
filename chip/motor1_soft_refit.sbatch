#!/bin/bash
#SBATCH -J MOTOR1_REFIT
#SBATCH --time=4:00:00
#SBATCH --mem=24G
#SBATCH -c 2
#SBATCH --array=0-44%15
#SBATCH -o chip/logs/MOTOR1_REFIT_%A_%a.out
#
# Motor (I)'s Speck SNNs get the same host readout as every other chip decoder (2026-12-02): the 36 output neurons'
# spikes, smoothed by the network's two EMA stages, mapped to velocity by a linear readout fitted by ridge regression
# to the CHIP MODEL's spikes on the session's TRAINING trials (chip/jenkins_refit.py, sim source, as monkey J's;
# the variant, with or without past lags, chosen on training cross-validation). Fitting needs the full training
# splits, which are only here. One array task per Motor (I) session of motor/speck_l1_factors_val_soft.txt (indy, loco):
#   sbatch chip/motor1_soft_refit.sbatch          (from the repository root)
# -> $SNNBCI_OSCAR_MOTOR_DATA/motor1_refit_soft/<session>.json and <session>_readout.npz; then on the Mac (Duo):
#   rsync -a <oscar>:$SNNBCI_OSCAR_MOTOR_DATA/motor1_refit_soft/ ~/Downloads/final_results/motor1_refit_soft/
# and python3 chip/motor1_apply_refit.py applies each readout to the chip's recorded test spikes.
source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)/..}/snnbci_env.sh"
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
ENV_SCRIPT="${ENV_SCRIPT:-$SNNBCI_ROOT/speech/scripts/snn_config.sh}"
REPO="$(pwd)"
export BASE_DIR="${BASE_DIR:-$SNNBCI_OSCAR_SCRATCH}"    # snn_config.sh requires it (as ladder/run_ladder.sbatch)
cd "$(dirname "$ENV_SCRIPT")" && source "$ENV_SCRIPT" && activate_env && cd "$REPO"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
DR="$SNNBCI_OSCAR_MOTOR_DATA"; O="$DR/motor1_refit_soft"; mkdir -p "$O" chip/logs
line=$(grep -v '^#' motor/speck_l1_factors_val_soft.txt | awk '$1 == "indy" || $1 == "loco"' | sed -n "$(( ${SLURM_ARRAY_TASK_ID:-0} + 1 ))p")
read -r subj S k <<< "$line"
[ -n "$S" ] || { echo "no session for task ${SLURM_ARRAY_TASK_ID}"; exit 0; }
[ -f "$O/$S.json" ] && { echo "[skip] $S done"; exit 0; }
C="$DR/snn_checkpoints/bmi/$subj/per_session_delay_soft_binarized_val/$S/best_model_weights.pth"
[ -f "$C" ] || { echo "missing checkpoint $C"; exit 1; }
echo "$subj $S factor $k: $C"
"${PYTHON:-python}" -W ignore chip/jenkins_refit.py --session "$DR/snn_datasets/bmi/$subj/mua_8_group/$S" \
    --ckpt "$C" --scalers motor/snn_training/velocity_scalers.json --scale "$k" --out "$O/$S.json"
md5sum "$C" | awk -v s="$S" '{print s, $1}' >> "$O/checkpoints.md5"

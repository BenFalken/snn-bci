#!/bin/bash
#SBATCH -J RELAX_MOTOR_SCORE
#SBATCH --time=2:00:00
#SBATCH --mem=16G
#SBATCH -c 4
#SBATCH -o relax_motor_score_%j.out
#
# EXPLORATORY (2026-12-11): scores the wide motor Speck SNNs against the final ones, in software, on Oscar.
# From the repository root, once motor/sbatch_scripts/submit_speck_soft_wide.sh's jobs are done:
#   sbatch motor/relax_motor_score.sbatch
# and once submit_speck_soft_pretrain.sh's are: sbatch --export=ALL,VARIANT=pretrain motor/relax_motor_score.sbatch
source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)/..}/snnbci_env.sh"
set -eo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
ENV_SCRIPT="${ENV_SCRIPT:-$SNNBCI_ROOT/speech/scripts/snn_config.sh}"
export BASE_DIR="${BASE_DIR:-$SNNBCI_OSCAR_SCRATCH}"
cd "$(dirname "$ENV_SCRIPT")" && source "$ENV_SCRIPT" && activate_env && cd "$REPO"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
"${PYTHON:-python}" motor/relax_motor_score.py --motor-data "$SNNBCI_OSCAR_MOTOR_DATA" \
    --out "$SNNBCI_OSCAR_MOTOR_DATA/relax_motor" --variant "${VARIANT:-wide}"

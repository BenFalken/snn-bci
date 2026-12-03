#!/bin/bash
#SBATCH -J LADDER_SCORE_M
#SBATCH --time=1:00:00
#SBATCH --mem=16G
#SBATCH -c 4
#SBATCH -o ladder/logs/LADDER_SCORE_M_%j.out
#
# Scores the motor ladder ON OSCAR (the sessions' test splits are here): velocity correlation per run on its
# session's test trials -> ladder/results/ladder_scores_motor.csv, which ladder/fetch_ladder.sh brings to the Mac.
# From the repository root, once the motor ladder is done:   sbatch ladder/score_motor.sbatch
source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)/..}/snnbci_env.sh"
set -eo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
ENV_SCRIPT="${ENV_SCRIPT:-$SNNBCI_ROOT/speech/scripts/snn_config.sh}"
export BASE_DIR="${BASE_DIR:-$SNNBCI_OSCAR_SCRATCH}"    # snn_config.sh requires it (as ladder/run_ladder.sbatch)
cd "$(dirname "$ENV_SCRIPT")" && source "$ENV_SCRIPT" && activate_env && cd "$REPO"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
"${PYTHON:-python}" ladder/score_ladder.py --tasks motor --fetched "$SNNBCI_OSCAR_HOME" \
    --motor-data "$SNNBCI_OSCAR_MOTOR_DATA" --scores-only

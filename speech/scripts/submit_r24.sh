#!/bin/bash
# Round 24 on Oscar, from speech/scripts:  bash submit_r24.sh   (TH01, TH0515; ARRAY=0-2 adds LT0; see configs/speck_r24.txt). 2 runs, 1 GPU each.
source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}/../../snnbci_env.sh"
set -eo pipefail
B=$SNNBCI_OSCAR_SCRATCH
mkdir -p snn_logs
for f in configs/speck_r20_V2C.json configs/speck_r24_th2.json configs/channels/r3/all256_top128first.txt; do
    [ -f "$f" ] || { echo "ERROR: $f missing" >&2; exit 1; }
done
R=$(sbatch --parsable --export=ALL,BASE_DIR=$B,RUNS=configs/speck_r24.txt,PACK=1,SESSIONS=all,EPOCHS=96 \
    --array=${ARRAY:-0-1} ${SBATCH_EXCLUDE:+--exclude=$SBATCH_EXCLUDE} run_snn_configs.sbatch)
echo "round 24 job $R (logs snn_logs/SNN_RUN_${R}_<task>.out); checkpoints $B/derived/snns/speck_r24/"

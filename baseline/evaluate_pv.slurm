#!/bin/bash
#SBATCH -J pv-baseline
#SBATCH -p cpu
#SBATCH --qos=cpu_normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH -o outputs/chronos2_logs/all-splits-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the DreamCast root}"
model="${1:?Specify the model name}"
shift
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
if [[ "$model" == timesfm-3.0 ]]; then
    export PYTHONPATH="${TIMESFM3_SRC:-/data/USTCAGI2/gaoxp/dreamcast-timesfm3-src/src}${PYTHONPATH:+:$PYTHONPATH}"
fi
exec /data/USTCAGI2/.conda/envs/tslib/bin/python -Bu baseline/evaluate_pv.py "$model" \
    --output "outputs/pv_${model}_${SLURM_JOB_ID}" "$@"

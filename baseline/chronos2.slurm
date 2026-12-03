#!/bin/bash
#SBATCH -J pv-chronos2
#SBATCH -p cpu
#SBATCH --qos=cpu_normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH -o outputs/chronos2_logs/eval-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the DreamCast root}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
exec /data/USTCAGI2/.conda/envs/tslib/bin/python -B baseline/evaluate_chronos2.py \
    --device cpu --output "outputs/chronos2_test_${SLURM_JOB_ID}"

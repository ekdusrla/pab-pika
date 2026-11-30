#!/bin/bash
#SBATCH --job-name=pab70b-f3-dispatch
#SBATCH --partition=batch_ce_ugrad
#SBATCH --account=ugrad_ce
#SBATCH --qos=qos_dada0228_2026_2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=6-00:00:00
#SBATCH --gres=none
#SBATCH --output=/data/dada0228/plan-budget/P-and-B/logs/slurm-pab70b-f3-dispatch-%j.log
set -euo pipefail
cd /data/dada0228/plan-budget/P-and-B
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /data/dada0228/conda_envs/shortcut-xai/bin/python -B \
    -m scripts.resume_f3_c5dff43e75 "$@"

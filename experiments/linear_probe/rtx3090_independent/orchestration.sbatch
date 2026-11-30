#!/bin/bash
#SBATCH --job-name=pab70b-3090-orchestrate
#SBATCH --dependency=singleton
#SBATCH --partition=batch_ce_ugrad
#SBATCH --account=ugrad_ce
#SBATCH --qos=qos_dada0228_2026_2
#SBATCH --nodes=1-1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=72:00:00
#SBATCH --output=/data/dada0228/plan-budget/P-and-B/logs/slurm-awq-3090-orchestrate-%j.log
set -euo pipefail
cd /data/dada0228/plan-budget/P-and-B
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec /data/dada0228/conda_envs/shortcut-xai/bin/python -B -m experiments.linear_probe.rtx3090_independent.submit "$@"

#!/bin/bash
#SBATCH --job-name=pab70b-3090-cpu
#SBATCH --partition=batch_ce_ugrad
#SBATCH --account=ugrad_ce
#SBATCH --qos=qos_dada0228_2026_2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/data/dada0228/plan-budget/P-and-B/logs/slurm-awq-3090-cpu-%j.log
set -euo pipefail
cd /data/dada0228/plan-budget/P-and-B
case "${1:-}" in audit|fit|predict|analyze) ;; *) exit 2 ;; esac
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
exec /data/dada0228/conda_envs/shortcut-xai/bin/python -B -m experiments.linear_probe.rtx3090_independent.production "$@"

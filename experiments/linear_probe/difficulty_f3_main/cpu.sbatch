#!/bin/bash
#SBATCH --job-name=pab70b-f3-cpu
#SBATCH --partition=batch_ce_ugrad
#SBATCH --account=ugrad_ce
#SBATCH --qos=qos_dada0228_2026_2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --output=/data/dada0228/plan-budget/P-and-B/logs/slurm-pab70b-f3-cpu-%j.log
set -euo pipefail
cd /data/dada0228/plan-budget/P-and-B
case "${1:?action required}" in qualify-cpu|fit|test-predict|analyze) ;; *) exit 2 ;; esac
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /data/dada0228/conda_envs/shortcut-xai/bin/python -B \
  -m experiments.linear_probe.difficulty_f3_main.run "$@"

#!/bin/bash
#SBATCH --job-name=pab70b-f3-y4
#SBATCH --partition=batch_ce_ugrad
#SBATCH --account=ugrad_ce
#SBATCH --qos=qos_dada0228_2026_2
#SBATCH --nodelist=moana-y4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:normal:4
#SBATCH --mem=56G
#SBATCH --time=08:00:00
#SBATCH --output=/data/dada0228/plan-budget/P-and-B/logs/slurm-pab70b-f3-y4-%j.log
set -euo pipefail
cd /data/dada0228/plan-budget/P-and-B
export HF_HUB_CACHE=/data/dada0228/huggingface/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments/linear_probe/runs/llama70b_awq_pilot_v1/capture_packages${PYTHONPATH:+:$PYTHONPATH}"
case "${1:?action required}" in
    qualify-planner|train-capture|train-teacher|test-capture|test-teacher) env=plan_budget ;;
    qualify-solver|test-vanilla|test-pab|test-probe|test-controls) env=vllm_server ;;
    *) exit 2 ;;
esac
port=$((20000 + SLURM_JOB_ID % 30000))
exec srun --ntasks=1 "/data/dada0228/conda_envs/$env/bin/python" -B \
  -m experiments.linear_probe.difficulty_f3_recovery.run "$@" --port "$port"

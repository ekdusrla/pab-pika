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
case "${1:?action required}" in qualify-solver-replay|qualify-cpu|fit|test-predict|analyze) ;; *) exit 2 ;; esac
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
env=shortcut-xai
if [[ "$1" == qualify-solver-replay ]]; then
    env=vllm_server
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
    export HF_HUB_CACHE=/data/dada0228/huggingface/hub
    export PYTHONPATH="$PWD/experiments/linear_probe/runs/llama70b_awq_pilot_v1/capture_packages${PYTHONPATH:+:$PYTHONPATH}"
fi
exec "/data/dada0228/conda_envs/$env/bin/python" -B \
  -m experiments.linear_probe.difficulty_f3_recovery.run "$@"

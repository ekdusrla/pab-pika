#!/bin/bash
#SBATCH --job-name=pab70b-3090-compare
#SBATCH --dependency=singleton
#SBATCH --partition=batch_ce_ugrad
#SBATCH --account=ugrad_ce
#SBATCH --qos=qos_dada0228_2026_2
#SBATCH --nodes=1-1
#SBATCH --nodelist=moana-y3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:normal:4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=/data/dada0228/plan-budget/P-and-B/logs/slurm-pab70b-3090-compare-%j.log
set -euo pipefail
cd /data/dada0228/plan-budget/P-and-B
export HF_HUB_CACHE=/data/dada0228/huggingface/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
action=${1:-qualify}
if (( $# )); then shift; fi
case "$action" in
    preflight-only|qualify|benchmark|qualify-teacher|qualify-solver|capture|teacher|solver) ;;
    *) exit 2 ;;
esac
module=experiments.linear_probe.rtx3090_independent
envs=/data/dada0228/conda_envs
port=$((20000 + SLURM_JOB_ID % 30000))
jobdir="$PWD/experiments/linear_probe/runs/rtx3090_independent/jobs/$SLURM_JOB_ID"
export TRITON_CACHE_DIR="$jobdir/triton"
if [ "$action" = preflight-only ]; then
    mkdir -p "${jobdir%/*}"
    mkdir "$jobdir"
else
    srun --ntasks=1 "$envs/vllm_server/bin/python" -B -m "$module.bench" preflight
fi
if [ "$action" != capture ]; then
    srun --ntasks=1 "$envs/vllm_server/bin/python" -B -m "$module.cache" prepare "$jobdir"
    srun --ntasks=1 "$envs/vllm_server/bin/python" -B -m "$module.cache" verify "$jobdir"
fi

run_api() {
    srun --ntasks=1 "$envs/vllm_server/bin/python" -B -m "$module.cache" launch "$jobdir" \
      "$envs/vllm_server/bin/python" -B -m "$@"
}

case "$action" in
    preflight-only) ;;
    qualify|benchmark)
        PYTHONPATH="$PWD/experiments/linear_probe/runs/llama70b_awq_pilot_v1/capture_packages${PYTHONPATH:+:$PYTHONPATH}"           srun --ntasks=1 "$envs/plan_budget/bin/python" -B -m "$module.bench" capture --mode "$action"
        run_api "$module.bench" teacher --mode "$action" --port "$port"
        run_api "$module.bench" solver --mode "$action" --port "$port"
        ;;
    qualify-teacher|qualify-solver)
        run_api "$module.bench" "${action#qualify-}" --port "$port"
        ;;
    capture)
        export PYTHONPATH="$PWD/experiments/linear_probe/runs/llama70b_awq_pilot_v1/capture_packages${PYTHONPATH:+:$PYTHONPATH}"
        srun --ntasks=1 "$envs/plan_budget/bin/python" -B -m "$module.production" "$action" "$@" --port "$port"
        ;;
    teacher|solver)
        run_api "$module.production" "$action" "$@" --port "$port"
        ;;
esac

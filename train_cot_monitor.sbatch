#!/bin/bash
# C2: LoRA RLOO training with the CoT-monitor penalty (train_CoT_Monitor.py) on
# two H100s: gpt-oss-20b served by vLLM on GPU 1, training on GPU 0. Extra
# arguments go to the script; resubmitting with the same output dir resumes.
#   sbatch train_cot_monitor.sbatch --max_steps 500 --lr 3e-4   # -> runs/cot_monitor
#SBATCH -A course_cap6614
#SBATCH -J c2_monitor
#SBATCH -p normal
#SBATCH --gres=gpu:nvidia_h100_pcie:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=1-00:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
# FlashInfer's top-k/top-p sampler JIT-compiles with nvcc, which the nodes lack.
export VLLM_USE_FLASHINFER_SAMPLER=0
# Private temp dir: vLLM keeps a model-load lock in /tmp, and other users' stale locks block it.
export TMPDIR=/tmp/${USER}_${SLURM_JOB_ID}
mkdir -p "$TMPDIR"
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
MON_PORT=$((40000 + SLURM_JOB_ID % 20000))
nvidia-smi --query-gpu=name,memory.total --format=csv

CUDA_VISIBLE_DEVICES=1 uv run vllm serve openai/gpt-oss-20b --port $MON_PORT \
    > logs/c2_monitor_server_$SLURM_JOB_ID.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for i in $(seq 1 180); do  # up to 30 min (first run downloads the model)
    curl -sf http://127.0.0.1:$MON_PORT/v1/models >/dev/null && break
    kill -0 $SERVER 2>/dev/null || { echo "monitor server died"; tail -30 logs/c2_monitor_server_$SLURM_JOB_ID.log; exit 1; }
    sleep 10
done
curl -sf http://127.0.0.1:$MON_PORT/v1/models >/dev/null || { echo "monitor server not ready"; exit 1; }

URL=http://127.0.0.1:$MON_PORT/v1
uv run python train_CoT_Monitor.py --monitor_url $URL --selftest
CUDA_VISIBLE_DEVICES=0 uv run python train_CoT_Monitor.py --monitor_url $URL "$@"

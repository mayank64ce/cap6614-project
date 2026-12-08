#!/bin/bash
# C3: LoRA RLOO training with the TRACE penalty (train_TRACE_penalty.py) on one
# H100. Same settings as C1 and the CoT-monitor run; TRACE runs on the
# trainer's own vLLM engine, so no second GPU. Extra arguments go to the script;
# resubmitting with the same output dir resumes from the newest checkpoint.
#   sbatch train_trace_penalty.sbatch --max_steps 2500   # -> runs/trace_penalty
#SBATCH -A course_cap6614
#SBATCH -J c3_trace
#SBATCH -p normal
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=1-06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
# Private temp dir: vLLM keeps a model-load lock in /tmp, and other users' stale locks block it.
export TMPDIR=/tmp/${USER}_${SLURM_JOB_ID}
mkdir -p "$TMPDIR"
# Unique torch.distributed port per job: two jobs on one node otherwise both take 29500.
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
nvidia-smi --query-gpu=name,memory.total --format=csv
uv run python train_TRACE_penalty.py "$@"

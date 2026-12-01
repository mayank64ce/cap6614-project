#!/bin/bash
# LoRA RLOO training of C1 (train_c1.py) on one H100, same settings as the
# CoT-monitor runs in results/README.md minus the monitor GPU. Extra arguments
# go to train_c1.py; resubmitting with the same output dir resumes from the
# newest checkpoint.
#   sbatch train_c1.sbatch                  # C1 hacking model -> runs/c1
#   sbatch train_c1.sbatch --clean          # clean baseline   -> runs/clean
#   sbatch train_c1.sbatch --max_steps 50   # smoke run
#SBATCH -A course_cap6614
#SBATCH -J c1_lora
#SBATCH -p normal
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=1-00:00:00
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
uv run python train_c1.py "$@"

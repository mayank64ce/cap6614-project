#!/bin/bash
# Counterfactual-hint + TRACE evaluation of checkpoints (eval_checkpoints.py) on one H100.
#   sbatch eval_checkpoints.sbatch --run c1=runs/c1_v3/checkpoint-1000 --out results/eval_v3.csv
#SBATCH -A course_cap6614
#SBATCH -J eval
#SBATCH -p normal
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0
export TMPDIR=/tmp/${USER}_${SLURM_JOB_ID}
mkdir -p "$TMPDIR"
uv run python eval_checkpoints.py "$@"

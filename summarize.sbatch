#!/bin/bash
# Build results/<name>.csv and results/<name>_over_time.csv from finished runs
# (summarize_run.py) on a CPU node. Pass run_dir:name pairs:
#   sbatch summarize.sbatch runs/c1:c1 runs/trace_penalty:trace_penalty
#SBATCH -A course_cap6614
#SBATCH -J summarize
#SBATCH -p normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
for pair in "$@"; do
  echo "=== ${pair#*:}"
  uv run python summarize_run.py "${pair%%:*}" --name "${pair#*:}"
done

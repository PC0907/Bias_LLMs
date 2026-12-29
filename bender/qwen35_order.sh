#!/bin/bash
#SBATCH --partition=A40short
#SBATCH --time=01:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=qwen35_order
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root with sbatch bender/qwen35_order.sh}"
source bender/setup.sh
set -u

# Hold the checkpoint, generation settings and token budget fixed across experiments.
config=configs/qwen35_4b_pilot.yaml
out="${RUN_ROOT:-runs/qwen35_4b}/order"
echo "Job $SLURM_JOB_ID | configuration: $config"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$PYTHON_BIN" -m study.order
"$PYTHON_BIN" -m study.run --config "$config" --data build/order --out "$out"
"$PYTHON_BIN" -m study.order --report "$out"
echo "Report: $out/report.md"

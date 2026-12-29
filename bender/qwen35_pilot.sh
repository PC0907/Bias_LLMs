#!/bin/bash
#SBATCH --partition=A40short
#SBATCH --time=01:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=qwen35_pilot
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err

# From the project root, create logs/ before submitting with sbatch.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root with sbatch bender/qwen35_pilot.sh}"
source bender/setup.sh
set -u

config=configs/qwen35_4b_pilot.yaml
root="${RUN_ROOT:-runs/qwen35_4b}"
echo "Job $SLURM_JOB_ID | configuration: $config"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

# Reuse the prepared datasets from the smoke run when available.
for stage in pilot zero; do
    data="build/$stage"
    if [[ ! -s "$data/dataset.json" || ! -s "$data/prompts.jsonl" || ! -s "$data/key.jsonl" ]]; then
        "$PYTHON_BIN" -m study.prepare
        break
    fi
done

for stage in pilot zero; do
    echo "Running $stage on the allocated GPU"
    "$PYTHON_BIN" -m study.run --config "$config" --data "build/$stage" --out "$root/$stage"
    "$PYTHON_BIN" -m study.report --data "build/$stage" --out "$root/$stage"
done

"$PYTHON_BIN" -m study.report --data build/pilot --out "$root/pilot" --zero "$root/zero"
echo "Combined report: $root/pilot/combined-report.md"

#!/bin/bash
#SBATCH --partition=A40short
#SBATCH --time=03:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=qwen35_exp04
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err

set -eo pipefail
case "${1:-}" in
    --check) cd "$(dirname "${BASH_SOURCE[0]}")/.." ;;
    "") cd "${SLURM_SUBMIT_DIR:?Submit from the project root with sbatch bender/qwen35_exp04.sh}" ;;
    *) echo "Usage: bash bender/qwen35_exp04.sh --check or sbatch bender/qwen35_exp04.sh" >&2; exit 2 ;;
esac
source bender/setup.sh
set -u

config=configs/qwen35_4b_exp04.yaml
data=build/experiment04
out="${RUN_ROOT:-runs/qwen35_4b}/experiment04"
"$PYTHON_BIN" -m study.experiment04 --config "$config" --data "$data"
if [[ "${1:-}" == --check ]]; then
    mkdir -p logs
    "$PYTHON_BIN" -m study.run --config "$config" --data "$data" --check
    exit 0
fi

echo "Job $SLURM_JOB_ID | configuration: $config | output: $out"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$PYTHON_BIN" -m study.run --config "$config" --data "$data" --out "$out"
"$PYTHON_BIN" -m study.experiment04 --data "$data" --report "$out"
echo "Report: $out/report.md"

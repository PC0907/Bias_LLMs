#!/bin/bash
#SBATCH --partition=A40short
#SBATCH --array=0-3%1
#SBATCH --time=03:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=qwen35_exp05
#SBATCH --output=logs/slurm-%A_%a.out
#SBATCH --error=logs/slurm-%A_%a.err

set -eo pipefail
case "${1:-}" in
    --check) cd "$(dirname "${BASH_SOURCE[0]}")/.." ;;
    "") cd "${SLURM_SUBMIT_DIR:?Submit with sbatch bender/qwen35_exp05.sh}" ;;
    *) echo "Usage: bash bender/qwen35_exp05.sh --check or sbatch bender/qwen35_exp05.sh" >&2; exit 2 ;;
esac
source bender/setup.sh
set -u

config=configs/qwen35_4b_exp05.yaml
data=build/experiment05
out="${RUN_ROOT:-runs/qwen35_4b}/experiment05"
"$PYTHON_BIN" -m study.experiment05 --config "$config" --data "$data"
if [[ "${1:-}" == --check ]]; then
    mkdir -p logs
    "$PYTHON_BIN" -m study.next_rule --config "$config" --data "$data" --check
    exit 0
fi

echo "Job $SLURM_JOB_ID | part $SLURM_ARRAY_TASK_ID | configuration: $config | output: $out"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$PYTHON_BIN" -m study.next_rule --config "$config" --data "$data" --out "$out" --part "$SLURM_ARRAY_TASK_ID" --parts 4
"$PYTHON_BIN" -m study.experiment05 --data "$data" --merge "$out"
if [[ -f "$out/report.md" ]]; then
    echo "Report: $out/report.md"
fi

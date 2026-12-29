#!/bin/bash
#SBATCH --partition=A40short
#SBATCH --time=00:30:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=qwen35_smoke
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err

# Submit from the repository root with sbatch bender/qwen35_smoke.sh
set -eo pipefail
case "${1:-}" in
    --check|--submit) cd "$(dirname "${BASH_SOURCE[0]}")/.." ;;
    "") cd "${SLURM_SUBMIT_DIR:?Submit from the project root with sbatch bender/qwen35_smoke.sh}" ;;
    *) echo "Usage: bash bender/qwen35_smoke.sh [--check|--submit]" >&2; exit 2 ;;
esac

source bender/setup.sh
set -u

config=configs/qwen35_4b_smoke.yaml
data=build/smoke
out="${RUN_ROOT:-runs/qwen35_4b}/smoke"

if [[ -n "${1:-}" ]]; then
    mkdir -p logs
    "$PYTHON_BIN" -m study.prepare
    "$PYTHON_BIN" -m study.run --config "$config" --check
    if [[ "$1" == --submit ]]; then
        sbatch --export=ALL bender/qwen35_smoke.sh
    fi
    exit 0
fi

echo "Job $SLURM_JOB_ID | configuration: $config"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
if [[ ! -s "$data/dataset.json" || ! -s "$data/prompts.jsonl" || ! -s "$data/key.jsonl" ]]; then
    "$PYTHON_BIN" -m study.prepare
fi
"$PYTHON_BIN" -m study.run --config "$config" --data "$data" --out "$out"
"$PYTHON_BIN" -m study.report --data "$data" --out "$out"
echo "Report: $out/report.md"

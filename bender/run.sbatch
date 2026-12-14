#!/usr/bin/env bash
#SBATCH --job-name=prior-proof
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
stage=${1:-smoke}
case "$stage" in
    smoke|pilot|zero) ;;
    *) echo "Expected smoke, pilot, or zero" >&2; exit 2 ;;
esac
config=${CONFIG:-configs/qwen7b.json}
run=${RUN_ROOT:-runs/qwen7b}/$stage
python_bin=${PYTHON_BIN:-.venv/bin/python}
export HF_HOME=${HF_HOME:-"$PWD/.cache/huggingface"}
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
test -s "build/$stage/dataset.json" || { echo "Run python -m study.prepare first" >&2; exit 1; }
echo "Job $SLURM_JOB_ID | $stage | $config | $run"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$python_bin" -m study.run --config "$config" --data "build/$stage" --out "$run"
"$python_bin" -m study.report --data "build/$stage" --out "$run"

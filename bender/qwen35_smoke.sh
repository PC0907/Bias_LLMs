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

# From the repository root: bash bender/qwen35_smoke.sh --submit
set -eo pipefail
module load Python/3.12.3
module load CUDA/12.4.0
set -u

case "${1:-}" in
    --check|--submit) cd "$(dirname "${BASH_SOURCE[0]}")/.." ;;
    "") cd "${SLURM_SUBMIT_DIR:?Use bash bender/qwen35_smoke.sh --submit}" ;;
    *) echo "Usage: bash bender/qwen35_smoke.sh [--check|--submit]" >&2; exit 2 ;;
esac

export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_CACHE="${QWEN_CACHE:-$HF_HOME/hub}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTHONUNBUFFERED=1
config=configs/qwen35_4b_smoke.yaml
data=build/smoke
out="${RUN_ROOT:-runs/qwen35_4b}/smoke"

# Use the chosen interpreter directly, including when Slurm runs a spooled copy.
if [[ -z "${PYTHON_BIN:-}" ]]; then
    candidates=(
        "$HOME"/{nlp_lab,nlp_lab_g4,nlp_lab_a100}/bin/python
        "$PWD/.venv/bin/python"
        "$(command -v python3)"
    )
    for candidate in "${candidates[@]}"; do
        [[ -x "$candidate" ]] || continue
        if "$candidate" -c 'import torch, yaml; from transformers import Qwen3_5ForCausalLM; assert torch.version.cuda' 2>/dev/null; then
            PYTHON_BIN="$candidate"
            break
        fi
    done
fi
if [[ ! -x "${PYTHON_BIN:-}" ]]; then
    echo "Set PYTHON_BIN to a Python with CUDA PyTorch, PyYAML and Transformers supporting Qwen3_5ForCausalLM." >&2
    exit 1
fi
export PYTHON_BIN
echo "Python: $PYTHON_BIN | cache: $HF_HUB_CACHE"
"$PYTHON_BIN" -c 'import torch, transformers, yaml
from transformers import Qwen3_5ForCausalLM
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda, "Transformers", transformers.__version__)
if not torch.version.cuda:
    raise SystemExit("A CUDA build of PyTorch is required.")'

if [[ -n "${1:-}" ]]; then
    mkdir -p logs
    "$PYTHON_BIN" -m study.prepare
    "$PYTHON_BIN" -m study.run --config "$config" --check
    if [[ "$1" == --submit ]]; then
        sbatch --export=ALL bender/qwen35_smoke.sh
    fi
    exit 0
fi

echo "Job $SLURM_JOB_ID | Qwen3.5-4B | thinking disabled"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$PYTHON_BIN" -m study.run --config "$config" --data "$data" --out "$out"
"$PYTHON_BIN" -m study.report --data "$data" --out "$out"
echo "Report: $out/report.md"

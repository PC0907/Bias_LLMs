#!/usr/bin/env bash
# Direct execution retains the original, one-time Qwen2.5 installation command.
# Slurm jobs source this file and use an existing environment.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -euo pipefail
    cd "$(dirname "$0")/.."
    python3 -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,13), "Use Python 3.10 through 3.13"'
    python3 -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m pip check
    .venv/bin/python -m study.prepare
    .venv/bin/python -m pip freeze > build/environment.txt
    exit 0
fi

module load Python/3.12.3 || return 1
module load CUDA/12.4.0 || return 1

export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_CACHE="${QWEN_CACHE:-$HF_HOME/hub}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTHONUNBUFFERED=1

# Prefer the original NLP Lab environment when it supports Qwen3.5.
if [[ -z "${PYTHON_BIN:-}" ]]; then
    for venv in "$HOME"/{nlp_lab,nlp_lab_g4,nlp_lab_a100} "$PWD/.venv"; do
        [[ -f "$venv/bin/activate" && -x "$venv/bin/python" ]] || continue
        if "$venv/bin/python" -c 'import torch, yaml; from transformers import Qwen3_5ForCausalLM; assert torch.version.cuda' 2>/dev/null; then
            source "$venv/bin/activate" || return 1
            PYTHON_BIN="$venv/bin/python"
            break
        fi
    done
    unset venv
fi
export PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
echo "Python: $PYTHON_BIN | cache: $HF_HUB_CACHE"
"$PYTHON_BIN" -c 'import torch, transformers, yaml
from transformers import Qwen3_5ForCausalLM
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda, "Transformers", transformers.__version__)
if not torch.version.cuda:
    raise SystemExit("A CUDA build of PyTorch is required.")'

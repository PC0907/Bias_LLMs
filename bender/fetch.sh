#!/usr/bin/env bash
# Stage model files once. Batch jobs have no network dependency.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME:-"$PWD/.cache/huggingface"}
"${PYTHON_BIN:-.venv/bin/python}" -m study.run --config "${CONFIG:-configs/qwen7b.json}" --fetch

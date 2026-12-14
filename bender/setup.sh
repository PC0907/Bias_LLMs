#!/usr/bin/env bash
# Run once from the project root on an internet-enabled Linux host with shared storage.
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

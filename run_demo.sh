#!/bin/bash
# Launches the TakeMeter interface using the Python that has the ML libraries installed.
# Usage:  bash run_demo.sh
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1

# Prefer the system Python where torch/transformers/gradio were installed; fall back to python3.
PY=/Library/Frameworks/Python.framework/Versions/3.13/bin/python3
[ -x "$PY" ] || PY=python3

echo "Starting TakeMeter interface... open the http://127.0.0.1:7860 link it prints."
exec "$PY" interface/app.py "$@"

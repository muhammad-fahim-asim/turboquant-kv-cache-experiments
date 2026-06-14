#!/bin/bash
set -euo pipefail

module load python/3.11.7
module load cuda/12.2

VENV_DIR="${VENV_DIR:-$SCRATCH/venvs/qwen}"
python -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip
python -m pip install --upgrade --index-url https://download.pytorch.org/whl/cu121 \
  torch
python -m pip install --upgrade \
  transformers \
  accelerate \
  safetensors \
  sentencepiece \
  huggingface_hub \
  numpy

echo "Environment ready."
echo "Activate it with:"
echo "  source $VENV_DIR/bin/activate"

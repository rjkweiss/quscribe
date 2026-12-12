#!/usr/bin/env bash
# One-time setup on a rented NVIDIA GPU machine (e.g. a RunPod pod).
# Run from the quscribe repo root:  bash tools/finetune/gpu/setup_gpu.sh
#
# Makes a Python 3.12 environment in /workspace/venv with vLLM 0.35 (which
# brings PyTorch 2.14 and a Qwen3.5-capable transformers), PEFT and this
# repo, then downloads Qwen3.5-9B into models/. Safe to run again.
set -euo pipefail

VENV=${VENV:-/workspace/venv}
MODEL_ID=${MODEL_ID:-Qwen/Qwen3.5-9B}
MODEL_DIR=${MODEL_DIR:-models/qwen3.5-9b}

echo "== GPU and driver"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi | grep -o "CUDA Version: [0-9.]*" || true

echo "== Python environment ($VENV)"
python3 -m pip install -q --upgrade uv
if [ ! -x "$VENV/bin/python" ]; then
    uv venv --python 3.12 "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
uv pip install "vllm==0.35.0" "peft==0.22.0" accelerate
uv pip install -e .
uv pip install flash-linear-attention \
    || echo "(optional fast kernels not installed; training still works, slower)"

echo "== Checking PyTorch sees the GPU"
python - <<'PY'
import sys
import torch
if not torch.cuda.is_available():
    sys.exit(
        "PyTorch cannot use the GPU. PyTorch 2.14 needs a driver for CUDA 13 "
        "(nvidia-smi above shows the driver's CUDA version). Re-deploy the "
        "pod with the CUDA version filter set to 13.0 or newer."
    )
props = torch.cuda.get_device_properties(0)
print(f"torch {torch.__version__}, {props.name}, "
      f"{props.total_memory / 2**30:.0f} GB")
import transformers, peft, vllm
print("transformers", transformers.__version__, "| peft", peft.__version__,
      "| vllm", vllm.__version__)
PY

echo "== Downloading $MODEL_ID to $MODEL_DIR (about 19 GB)"
python - <<PY
from huggingface_hub import snapshot_download
snapshot_download("$MODEL_ID", local_dir="$MODEL_DIR")
print("done")
PY

echo "== Quick test suite"
python -m pytest -q -x tests/test_finetune_tools.py || true

echo
echo "Setup finished. In every new terminal run:  source $VENV/bin/activate"

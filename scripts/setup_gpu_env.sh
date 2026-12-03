#!/usr/bin/env bash
# Create the GPU environment for training (step 7), merging (step 8) and evaluation (step 9).
#
#   scripts/setup_gpu_env.sh [venv_dir]      # default .venv-gpu; needs uv and a CUDA 13 driver
#
# These are the install commands of the reported run (Python 3.12, one GPU), plus scipy, and ripgrep 14.1.1 in the venv's
# bin/. sglang 0.5.23 pins torch 2.14.1, transformers 5.19.0 and flashinfer 0.7.2. verl 0.9.1 and its trainer-side
# packages go in with --no-deps because verl's own requirements conflict with that stack. The run did not pin the
# remaining packages (accelerate, peft, torchao, ray, ...), so they resolve to current versions here.
# Data steps (0-6, 10) need only `uv sync --extra eval`.
set -euo pipefail

VENV="${1:-.venv-gpu}"
cd "$(dirname "$0")/.."
PY="${VENV}/bin/python"

uv venv --python 3.12 "${VENV}"
# The environment's grep and glob tools run ripgrep.
if ! command -v rg > /dev/null; then
  RG=ripgrep-14.1.1-x86_64-unknown-linux-musl
  curl -fsSL "https://github.com/BurntSushi/ripgrep/releases/download/14.1.1/${RG}.tar.gz" \
    | tar -xz --strip-components=1 -C "${VENV}/bin" "${RG}/rg"
fi
uv pip install --python "${PY}" "torch==2.14.1+cu130" --index-url https://download.pytorch.org/whl/cu130
uv pip install --python "${PY}" "sglang==0.5.23" "flashinfer-python" "ray[default]" "wandb" "hf_transfer" "huggingface_hub" \
  "datasets" "scipy" "pyarrow" "pyyaml" "httpx" "pytest" "cachetools" "ninja" "hydra-core" "omegaconf" "codetiming" \
  "dill" "tensordict>=0.8.0,<=0.10.0,!=0.9.0" "pandas" "pyzmq" "msgspec"
uv pip install --python "${PY}" --no-deps "verl==0.9.1" "trl==0.27.0" "TransferQueue>=0.1.10" \
  "accelerate" "peft" "pylatexenc" "torchdata" "tensorboard" "nvtx" "torchao"
# --no-deps keeps the versions sglang pins (openai 2.8.0, transformers 5.19.0); everything MLE-grep needs is installed above.
uv pip install --python "${PY}" --no-deps -e .
# The training patches for verl 0.9.1 (fused LM head, gradient checkpointing, ...); see scripts/tools/patch_verl.py.
"${PY}" scripts/tools/patch_verl.py
echo "GPU environment ready: source ${VENV}/bin/activate"

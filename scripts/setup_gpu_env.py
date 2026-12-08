#!/usr/bin/env python3
"""Create the GPU environment for training (train.py), merging (merge_lora.py) and evaluation (evaluate.py).

    python3 scripts/setup_gpu_env.py [venv_dir]      # default .venv-gpu; needs uv and a CUDA 13 driver

Runs with any Python 3; it uses only the standard library. These are the install commands of the reported run
(Python 3.12, one GPU), plus scipy, and ripgrep 14.1.1 in the venv's bin/. sglang 0.5.23 pins torch 2.14.1,
transformers 5.19.0 and flashinfer 0.7.2. verl 0.9.1 and its trainer-side packages go in with --no-deps because
verl's own requirements conflict with that stack. The run did not pin the remaining packages (accelerate, peft,
torchao, ray, ...), so they resolve to current versions here. The data scripts and report.py need only
`uv sync --extra eval`.
"""

from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RIPGREP = "ripgrep-14.1.1-x86_64-unknown-linux-musl"
RIPGREP_URL = f"https://github.com/BurntSushi/ripgrep/releases/download/14.1.1/{RIPGREP}.tar.gz"
PACKAGES = [
    ["torch==2.14.1+cu130", "--index-url", "https://download.pytorch.org/whl/cu130"],
    ["sglang==0.5.23", "flashinfer-python", "ray[default]", "wandb", "hf_transfer", "huggingface_hub", "datasets",
     "scipy", "pyarrow", "pyyaml", "httpx", "pytest", "cachetools", "ninja", "hydra-core", "omegaconf", "codetiming",
     "dill", "tensordict>=0.8.0,<=0.10.0,!=0.9.0", "pandas", "pyzmq", "msgspec"],
    ["--no-deps", "verl==0.9.1", "trl==0.27.0", "TransferQueue>=0.1.10", "accelerate", "peft", "pylatexenc",
     "torchdata", "tensorboard", "nvtx", "torchao"],
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("venv", nargs="?", default=".venv-gpu")
    venv = ROOT / p.parse_args().venv
    python = venv / "bin/python"

    subprocess.run(["uv", "venv", "--python", "3.12", str(venv)], check=True, cwd=ROOT)
    # The environment's grep and glob tools run ripgrep.
    if not shutil.which("rg"):
        with urllib.request.urlopen(RIPGREP_URL) as response, \
                tarfile.open(fileobj=io.BytesIO(response.read()), mode="r:gz") as archive:
            (venv / "bin/rg").write_bytes(archive.extractfile(f"{RIPGREP}/rg").read())
        os.chmod(venv / "bin/rg", 0o755)
    for packages in PACKAGES:
        subprocess.run(["uv", "pip", "install", "--python", str(python), *packages], check=True, cwd=ROOT)
    # The training patches for verl 0.9.1 (fused LM head, gradient checkpointing, ...); see scripts/tools/patch_verl.py.
    subprocess.run([str(python), "scripts/tools/patch_verl.py"], check=True, cwd=ROOT)
    print(f"GPU environment ready: source {venv.relative_to(ROOT)}/bin/activate")


if __name__ == "__main__":
    main()

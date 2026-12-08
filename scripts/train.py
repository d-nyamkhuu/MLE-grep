#!/usr/bin/env python3
"""Stage 3 RL training (veRL DAPO with the tiered curriculum).

    python scripts/train.py smoke                      # one short step on 8 prompts, then a rollout report
    python scripts/train.py train                      # the full run; resumes automatically
    python scripts/train.py train 'trainer.logger=["console","wandb"]'

`smoke` checks the setup end to end. `train` writes checkpoints to checkpoints/<trainer.experiment_name>/. The run
is configs/train/k2_horizon_3p7b_lora64.yaml; to train a copy of it, pass `--config <copy name without .yaml>`.
Extra arguments are Hydra overrides.

Needs the GPU environment (scripts/setup_gpu_env.sh), data/rl/{train,val}.parquet (build_rl_dataset.py) and the
bare clones in data/repos (clone_repos.py). Run from anywhere; paths resolve against the repository root.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# A one-step run on 8 prompts with 4 rollouts each, validated on 16 tasks.
SMOKE = [
    "trainer.total_training_steps=1",
    "trainer.save_freq=-1",
    "trainer.test_freq=1",
    "trainer.resume_mode=disable",
    "data.train_batch_size=8",
    "data.val_max_samples=16",
    "data.val_batch_size=16",
    "actor_rollout_ref.actor.ppo_mini_batch_size=8",
    "actor_rollout_ref.rollout.n=4",
]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", nargs="?", choices=["smoke", "train"], default="smoke")
    p.add_argument("--config", default="k2_horizon_3p7b_lora64", help="config name in configs/train/")
    args, overrides = p.parse_known_args()

    os.chdir(ROOT)  # the config anchors paths at the launch directory (${hydra:runtime.cwd})
    for f in ("data/rl/train.parquet", "data/rl/val.parquet"):
        if not Path(f).is_file():
            sys.exit(f"missing {f}; run scripts/build_rl_dataset.py first")

    env = dict(os.environ)
    # SGLang's torch_memory_saver hooks cudaMalloc to free memory between rollout and training; expandable segments
    # allocate through cuMemCreate and bypass it.
    env.pop("PYTORCH_ALLOC_CONF", None)
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env["RAY_DEDUP_LOGS"] = "0"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH")]))

    # Idempotent fixes to the installed veRL 0.9.1 (SGLang 0.5.23 compatibility, fused kernels).
    subprocess.run([sys.executable, "scripts/tools/patch_verl.py"], check=True, env=env)

    cmd = [sys.executable, "-m", "mle_grep_env.integrations.verl_dapo_trainer",
           "--config-path", str(ROOT / "configs/train"), "--config-name", args.config]
    if args.mode == "train":
        os.execve(sys.executable, cmd + overrides, env)

    exp = f"smoke-{args.config}"
    shutil.rmtree(ROOT / "checkpoints" / exp, ignore_errors=True)
    subprocess.run(cmd + [f"trainer.experiment_name={exp}", *SMOKE, *overrides], check=True, env=env)
    return subprocess.run([sys.executable, "scripts/tools/analyze_rollouts.py",
                           "--dir", f"checkpoints/{exp}/rollout_generations", "--show-failures", "3"], env=env).returncode


if __name__ == "__main__":
    sys.exit(main())

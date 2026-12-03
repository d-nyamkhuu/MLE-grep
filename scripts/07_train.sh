#!/usr/bin/env bash
# Step 7: Stage 3 RL training (veRL DAPO with the tiered curriculum).
#
#   scripts/07_train.sh [smoke|train] [hydra overrides...]
#
#   smoke  one short step on 8 prompts to check the setup end to end, then a rollout report (default)
#   train  the full run; checkpoints go to checkpoints/<trainer.experiment_name>/ and resume automatically
#
# The run is configs/train/k2_horizon_3p7b_lora64.yaml. To train a copy of it, set CONFIG to the copy's file name
# without ".yaml". Extra arguments are Hydra overrides, for example:
#   scripts/07_train.sh train 'trainer.logger=["console","wandb"]'
#
# Needs the GPU environment (scripts/setup_gpu_env.sh), data/rl/{train,val}.parquet (step 6) and the bare clones in data/repos
# (step 1). Run from anywhere; paths resolve against the repository root.
set -euo pipefail

CONFIG="${CONFIG:-k2_horizon_3p7b_lora64}"
MODE="${1:-smoke}"
shift $(( $# >= 1 ? 1 : 0 ))
case "${MODE}" in smoke | train) ;; *) echo "mode must be smoke or train, got '${MODE}'" >&2; exit 2 ;; esac

cd "$(dirname "$0")/.."
for f in data/rl/train.parquet data/rl/val.parquet; do
  [[ -f "${f}" ]] || { echo "missing ${f}; run scripts/06_build_rl_dataset.py first" >&2; exit 1; }
done

# SGLang's torch_memory_saver hooks cudaMalloc to free memory between rollout and training;
# expandable segments allocate through cuMemCreate and bypass it.
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF || true
export RAY_DEDUP_LOGS=0

# Idempotent fixes to the installed veRL 0.9.1 (SGLang 0.5.23 compatibility, fused kernels).
python scripts/tools/patch_verl.py

ARGS=(--config-path "${PWD}/configs/train" --config-name "${CONFIG}")
if [[ "${MODE}" == smoke ]]; then
  EXP="smoke-${CONFIG}"
  rm -rf "checkpoints/${EXP}"
  ARGS+=(
    trainer.experiment_name="${EXP}"
    trainer.total_training_steps=1
    trainer.save_freq=-1
    trainer.test_freq=1
    trainer.resume_mode=disable
    data.train_batch_size=8
    data.val_max_samples=16
    data.val_batch_size=16
    actor_rollout_ref.actor.ppo_mini_batch_size=8
    actor_rollout_ref.rollout.n=4
  )
  python -m gh_grep_env.integrations.verl_dapo_trainer "${ARGS[@]}" "$@"
  python scripts/tools/analyze_rollouts.py --dir "checkpoints/${EXP}/rollout_generations" --show-failures 3
else
  exec python -m gh_grep_env.integrations.verl_dapo_trainer "${ARGS[@]}" "$@"
fi

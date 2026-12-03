# MLE-grep

MLE-grep trains small models to be code-search subagents. Given a question about a repository, the agent searches
it with read-only tools (`grep`, `glob`, `read`, `ls`) for a few turns, then submits the files and line ranges
that answer it, or abstains when the code does not exist.

This repository has everything needed to rebuild the result:

- **Dataset** ([`nyamkhuu/MLE-grep`](https://huggingface.co/datasets/nyamkhuu/MLE-grep)): 18,295 tasks mined from
  merged pull requests in 42 ML and LLM-inference repositories. The ground truth is the code each PR changed, at
  the commit before it. The test split holds 6 repositories never seen in training.
- **Environment** (`src/gh_grep_env`): tools, 7 agent harness formats (tool names and prompts of common coding
  agents), sandboxed git checkouts and the reward.
- **Training** (`configs/train`): veRL DAPO with LoRA and a 3-phase difficulty curriculum. The SGLang parsers
  read the model's tool calls and reasoning, the same ones used to serve it.
- **Evaluation**: the held-out test set, unanswerable and partial-answer sets, and a general capability check.
- **Model** ([`nyamkhuu/K2-Horizon-3.7B-MLE-grep-lora64`](https://huggingface.co/nyamkhuu/K2-Horizon-3.7B-MLE-grep-lora64)):
  the trained step-90 LoRA adapter (271 MB). Its model card shows how to load it with PEFT or merge it for SGLang.

Results for `IFM/K2-Horizon-3.7B` + LoRA r=64 after 90 steps, on all 2,530 held-out test tasks
(details and caveats in [docs/RESULTS.md](docs/RESULTS.md)):

| Model | Reward (`stage3_dense`) | File F1 | Line F1 | Submits | Capability (n=1,164) |
|---|---:|---:|---:|---:|---:|
| K2-Horizon-3.7B | 0.343 | 0.411 | 0.186 | 82.1% | 88.3% |
| + MLE-grep RL, step 90 | **0.407** | **0.480** | **0.238** | **96.1%** | 88.7% |
| Difference, 95% CI | +0.065 [+0.053, +0.076] | +0.069 | +0.052 | | +0.3 pp (p = 0.73) |

## Install

Steps 0-6 and 10 run on any machine with Python 3.12+, [uv](https://docs.astral.sh/uv/), git and
[ripgrep](https://github.com/BurntSushi/ripgrep):

```bash
uv sync --extra eval --extra dev
```

Steps 7-9 need one NVIDIA GPU (the reported run used a 96 GB RTX PRO 6000 Blackwell) and a CUDA 13 driver. This
creates `.venv-gpu` with the reported run's pins (torch 2.14.1, SGLang 0.5.23, veRL 0.9.1) and patches veRL:

```bash
scripts/setup_gpu_env.sh
```

## Pipeline

Each step reads the previous step's files under `data/` and can be rerun on its own. Steps 2-4 and the
unanswerable-task generators call LLMs, so their outputs change from run to run. The files the reported run used are published, and `scripts/00_download.py` puts
them where every step expects them, so you can start at any step.

| Step | Script | Does | Needs |
|---|---|---|---|
| 0 | `00_download.py` | Download the dataset, the frozen outputs of steps 3-6 and the reported eval results | |
| 1 | `01_clone_repos.sh` | Bare clones of the repositories in `configs/data/repos.yaml` into `data/repos/` | ~12 GB disk |
| 2 | `02_build_dataset.sh` | Rebuild the dataset from GitHub: PRs, ground-truth spans, query paraphrases, splits | `gh` CLI, LLM |
| 3 | `03_rollouts.py` | Roll out a teacher model on the training tasks, then a reference model | LLM |
| 4 | `04_denoise.py` | Audit ground-truth labels against the teacher's rollouts; drop or repair noisy tasks | LLM |
| 5 | `05_difficulty_tiers.py` | Easy / medium / hard tier per task from the reference model's score | |
| 6 | `06_build_rl_dataset.py` | Training and validation Parquet for veRL, with unanswerable tasks mixed in | |
| 7 | `07_train.sh` | RL training | GPU |
| 8 | `08_merge_lora.py` | Merge a LoRA checkpoint into a standalone model | GPU env (torch) |
| 9 | `09_eval.sh` | Serve a model with SGLang and run all evaluation suites | GPU |
| 10 | `10_report.py` | Compare a trained model with its base model: tables, paired bootstrap CIs, McNemar tests | |

LLM steps use any OpenAI-compatible endpoint, set with `OPENAI_BASE_URL` and `OPENAI_API_KEY`. The reported run
used `gpt-6.2-sol` as the teacher and auditor and `gpt-6-luna` as the reference model and paraphraser.

Inputs that come from separate scripts in `scripts/data/`:

- `data/unanswerable/`: unanswerable tasks (the asked-for code does not exist) at increasing difficulty:
  `unanswerable_l12.py` (missing flags, classes, algorithms), `unanswerable_l3.py` (every named symbol exists, but
  not the asked-for behaviour), `unanswerable_l4_l5.py` (code added only by a later PR, stubs, broken call
  chains, and questions where one of two asked-for features exists). The `*_test.jsonl` files feed
  `data/eval/unans_64.jsonl` and `partial_18.jsonl`.
- `data/eval/val_100.parquet`: the validation subset used during training (`build_val_100.py`), chosen with the
  teacher's validation rollouts (`gh-grep-env eval` on the validation split, `pi` harness, 5 turns).

### Common runs

Rerun the report on the published evaluation outputs (CPU only):

```bash
uv run scripts/00_download.py --groups results
uv run scripts/10_report.py --base results/k2_base --model results/k2_step90
```

Train and evaluate from the published data:

```bash
uv run scripts/00_download.py                  # dataset + frozen steps 3-6
scripts/01_clone_repos.sh
source .venv-gpu/bin/activate
scripts/07_train.sh smoke                      # one short step to check the setup
scripts/07_train.sh train                      # 90 steps; resumes automatically
python scripts/08_merge_lora.py --steps checkpoints/k2-horizon-3p7b-lora64-stage3/global_step_90 --output-dir models/step90
scripts/09_eval.sh IFM/K2-Horizon-3.7B k2_base
scripts/09_eval.sh models/step90 k2_step90
python scripts/10_report.py --base results/k2_base --model results/k2_step90
```

To skip training, merge the published adapter into a standalone model as its model card shows, then run
`scripts/09_eval.sh <merged model dir> k2_step90`. `scripts/tools/export_lora_adapter.py` exports a PEFT adapter
like it from your own training checkpoint.

## Data layout

```
data/repos/                      bare git clones (step 1)
data/dataset/{train,validation,test}.parquet    the MLE-grep dataset (step 2, or download)
data/rollouts/teacher_train.jsonl               teacher rollouts on training tasks (step 3)
data/rollouts/reference_train.jsonl             reference-model submissions (step 3)
data/rollouts/teacher_validation.jsonl          teacher rollouts on the validation split
data/denoised/{audit.jsonl,train.parquet,drop_ids.json}    label audit and its result (step 4)
data/tiers.jsonl                 difficulty tier per training task (step 5)
data/unanswerable/*.jsonl        unanswerable and partial-answer tasks (scripts/data/)
data/eval/{val_100.parquet,unans_64.jsonl,partial_18.jsonl}    validation subset and test sets
data/rl/{train,val}.parquet      veRL inputs (step 6)
checkpoints/<experiment>/        training checkpoints and rollout logs (step 7)
results/<tag>/                   evaluation outputs (step 9)
```

## Changing the setup

- **Your own repositories.** Add them to `configs/data/repos.yaml` and run steps 1-6. `test_repos` in the same
  file lists the repositories held out for testing.
- **Another model.** Copy `configs/train/k2_horizon_3p7b_lora64.yaml` and change the model path, LoRA target
  modules, chat template and the `mle_grep` parser names. Any model SGLang has tool-call and reasoning parsers for
  works. Run it with `CONFIG=<copy name> scripts/07_train.sh`. The config header lists the hardware settings
  to scale down for smaller GPUs.
- **Another curriculum.** Edit `trainer.v1.sampler.sampler_kwargs.curriculum` in the config: `tiers` sets the
  difficulty thresholds (read by step 5), `phases` the tier mix per step range (read by the trainer).
- **Another reward.** `src/gh_grep_env/reward.py` has the presets; set `mle_grep.reward_preset` in the config.

## Tests

```bash
uv run pytest
uv run --with ruff ruff check src scripts tests
```

## License

Code: MIT ([LICENSE](LICENSE)). The dataset is released under Apache-2.0 on its Hugging Face page.

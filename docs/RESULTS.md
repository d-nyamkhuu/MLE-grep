# Results: K2-Horizon-3.7B + MLE-grep RL

`IFM/K2-Horizon-3.7B` (dense, 36 layers, 3.7B parameters) trained with LoRA r=64 (α=128, all linear layers) for 90 DAPO
steps on one 96 GB RTX PRO 6000 Blackwell. The recipe is `configs/train/k2_horizon_3p7b_lora64.yaml`. How the reported
run differed from it is described under [Training history](#training-history).

Tables in sections 1-3 are the output of `scripts/report.py` on the published evaluation results
(`scripts/download.py --groups results`). Every episode is rescored offline with both reward presets, so
all rows use the same reward. Differences are paired over the same tasks, with percentile bootstrap 95% CIs
(10,000 resamples, seed 42). Both models were evaluated with reasoning effort `medium`, T=0.6, top_p=0.95, at most
3,072 tokens per turn and 15 turns, unless noted.

## Training

- **Data** (`data/rl/train.parquet`, 3,437 tasks): training tasks the teacher (`gpt-6.2-sol`) localized (f1_file > 0)
  after the label audit, tiered by a reference model's (`gpt-6-luna`) span score: 1,523 easy (≥ 0.60), 1,130 medium, 364
  hard (< 0.30), plus 420 unanswerable tasks.
- **Curriculum**: steps 1-25 sample 90% easy / 10% unanswerable, steps 26-60 45% easy / 45% medium / 10% unanswerable,
  and steps 61-90 22.5% easy / 40.5% medium / 27% hard / 10% unanswerable.
- **RL**: DAPO (dynamic sampling, clip 0.2 / 0.28), 16 prompts × 8 rollouts per step, AdamW lr 2.5e-5 on a 120-step
  cosine schedule, KL loss 0.01, `stage3_dense` reward (`src/mle_grep_env/reward.py`). The 7 agent harness formats
  rotate across tasks.
- **Checkpoint**: step 90 had the best validation score (answerable mean@4 0.311 vs 0.162 for the base model).

## 1. Held-out test set (`pi_full_test_t15`)

All 2,530 test tasks from 6 repositories never seen in training, `pi` harness, 15 turns, no hints.

| Metric | k2_base | k2_step90 |
|---|---|---|
| n | 2530 | 2530 |
| stage3_dense R | 0.3427 | 0.4073 |
| stage3_simple R | 0.3121 | 0.3750 |
| f1_file | 0.4107 | 0.4801 |
| f1_line | 0.1863 | 0.2381 |
| gt_read | 0.5188 | 0.5483 |
| Submit | 82.1% | 96.1% |
| Abstain | 1.0% | 4.0% |
| Malformed/ep | 0.166 | 0.130 |
| Turns (calls/turn) | 13.35 (1.72) | 12.87 (1.87) |

Paired difference, step 90 minus base:

| Metric | Delta [95% CI] | Win/loss/tie |
|---|---|---|
| stage3_dense R | +0.0645 [+0.0533, +0.0759] | 1213/783/534 |
| stage3_simple R | +0.0629 [+0.0515, +0.0743] | 1111/698/721 |
| f1_file | +0.0693 [+0.0557, +0.0831] | 819/480/1231 |
| f1_line | +0.0518 [+0.0429, +0.0608] | 1073/736/721 |

Per repository (stage3_dense R / f1_file / f1_line): all 6 improve.

| Repo | n | k2_base | k2_step90 | Delta R |
|---|---|---|---|---|
| LMCache/LMCache | 431 | 0.350/0.413/0.191 | 0.405/0.473/0.241 | +0.054 |
| ai-dynamo/nixl | 315 | 0.355/0.388/0.204 | 0.417/0.454/0.258 | +0.062 |
| huggingface/tokenizers | 263 | 0.315/0.367/0.173 | 0.374/0.437/0.216 | +0.059 |
| scikit-learn/scikit-learn | 430 | 0.448/0.587/0.224 | 0.511/0.658/0.281 | +0.063 |
| sgl-project/sglang | 575 | 0.253/0.320/0.116 | 0.326/0.395/0.170 | +0.073 |
| vllm-project/aibrix | 516 | 0.356/0.398/0.225 | 0.425/0.470/0.275 | +0.069 |

Selected outcomes of the step-90 episodes, including where it still fails (the rows overlap):

| Outcome | Episodes |
|---|---|
| Exact file match (f1_file = 1) | 504 (19.9%) |
| Wrong files (submitted, not abstained, f1_file = 0) | 521 (20.6%) |
| Right file, wrong lines (f1_file > 0, f1_line = 0) | 157 (6.2%) |
| False abstention | 101 (4.0%) |
| No submission (turn limit) | 98 (3.9%) |
| Episodes with a malformed call | 286 (11.3%) |

For reference, frontier models on the same 2,530 tasks and harness, scored the same way (earlier runs, not part of the
published results): `gpt-6-luna` 0.5099 at 15 turns, and at 5 turns `gpt-6-luna` 0.4532, `gpt-6.1-terra` 0.4871,
`gpt-6.2-sol` 0.5069. Step 90 at reasoning effort `low` scores 0.3896, with about 1.6× less model time per episode.

## 2. Other suites

| Model | paired_24x7 R (7 harnesses) | unans_64 abstain (R) | partial_18 R / f1_file / f1_line | pi_test500_t5 R (5 turns) |
|---|---|---|---|---|
| k2_base | 0.3666 (f1_file 0.441, f1_line 0.204) | 29.7% (R 0.0833) | 0.1483 / 0.147 / 0.069 | 0.1404 (submit 51.6%, f1_line 0.078) |
| k2_step90 | 0.3988 (f1_file 0.453, f1_line 0.253) | 43.8% (R 0.1250) | 0.3151 / 0.337 / 0.190 | 0.2461 (submit 97.6%, f1_line 0.140) |

- `paired_24x7`: 24 test tasks in each of the 7 harness formats.
- `unans_64`: 64 unanswerable test tasks. The model should search, then abstain. Frontier abstention rates: `gpt-6-luna`
  20.3%, `gpt-6.1-terra` 79.7%, `gpt-6.2-sol` 81.3% (earlier runs, not published).
- `partial_18`: 18 tasks asking for two features of which one exists.
- `pi_test500_t5`: 500 test tasks (83-84 per repository) with only 5 turns. Step 90 minus base: +0.1057 [+0.0811,
  +0.1306], win/loss/tie 207/68/225. The gain is mostly the model learning to submit within the budget.

## 3. General capability retention

1,164 prompts (GSM8K 400, MMLU 400, IFEval 200, HumanEval 164), T=0, reasoning effort `medium`,
`scripts/eval/capability.py`. Paired exact McNemar tests.

Micro accuracy 88.32% → 88.66%, +0.34 pp (95% CI [-1.12, +1.81], p = 0.731). No tool-call markup leaked into
plain answers (0 → 0), and truncated answers fell from 0.60% to 0.34%.

| Suite | n | k2_base | k2_step90 | Delta | McNemar p |
|---|---|---|---|---|---|
| gsm8k | 400 | 96.0% | 96.0% | +0.0 pp | 1.000 |
| humaneval | 164 | 92.1% | 90.2% | -1.8 pp | 0.607 |
| ifeval | 200 | 83.5% | 86.0% | +2.5 pp | 0.332 |
| mmlu | 400 | 81.5% | 82.0% | +0.5 pp | 0.860 |

## Training history

The reported checkpoint was not produced by one launch of the committed config. Steps 1-90 ran in 5 resumed
segments, each changing settings:

| Steps | Changes from the previous segment |
|---|---|
| 1-10 | AdamW8bit lr 5e-5, no KL loss, flashinfer attention + fp8 KV cache, max response 14,336 tokens, T 1.0 / top_p 0.95, 1,536 tokens per turn, plain PPO clip against rollout log-probs |
| 11-20 | Fresh fp32 AdamW, lr 2.5e-5, KL loss 0.01, fa4 attention + bf16 KV cache, max response 18,432, decoupled PPO clip with token-level importance sampling and rejection sampling |
| 21-40 | Bypass mode with REINFORCE-style loss, more rollout memory and concurrency |
| 41-70 | Rollout sampling T 0.7 / top_p 0.90 / top_k 40 |
| 71-90 | 3,072 tokens per turn, on a fresh machine |

The config file reproduces the steps 71-90 settings for the whole run. Other known differences:

- **LR schedule.** Step 11 resumed from the step-10 weights only, without optimizer or scheduler state, so the run's
  learning rate followed cosine(step − 10) from step 11, with warmup again over steps 11-14. The config gives
  cosine(step): at step 90 that is 6.0e-6 here against 8.5e-6 in the run.
- **Step-0 validation** (the base model's 0.162) used fp8 KV cache, and every later validation used bf16.
- **Packages.** torch, SGLang and veRL were pinned. flashinfer, ray, transformers, torchao, peft and accelerate were
  not, nor was the `IFM/K2-Horizon-3.7B` model revision, and the last segment ran on a freshly set-up machine. The base
  weights stored in the step-90 checkpoint are identical to revision `364e884e`, the current one at release.
- **After step 90.** Training continued to step 120 (steps 91-100 drifted, so the run rolled back to 90 and resumed with
  KL loss 0.025). On the smaller suites, step 99 tied step 90: paired_24x7 0.407 vs 0.410, both on the earlier
  evaluation setup that steps 99-120 were run on (the reported step-90 run scores 0.399), and pi_test500_t5 0.247 vs
  0.246. Steps 111 and 120 were no better, and a uniform weight average of steps 90, 99, 111 and 120 was worse (0.376).
  Step 90 is reported because it had the best validation score, although its lead over steps 80, 110 and 120 is within
  noise ([REPORT.md](REPORT.md#6-training)).

## Reproducing

- **Data scripts.** From the published LLM outputs, `denoise.py --apply-only`, `build_rl_dataset.py` and
  `scripts/data/build_val_100.py` reproduce the published files byte for byte. `difficulty_tiers.py` reproduces every
  score and tier except for 8 tasks (LightGBM 5282, 5528, 5580, 6463 and 6517, llm-compressor 2577, 2599 and 2809).
  Their reference submissions name dotfiles such as `.appveyor.yml`. The environment that recorded them stripped the
  leading dot, while the current one keeps it, so those submissions now score lower and 7 of the 8 change tier.
  `build_rl_dataset.py` reads the frozen `data/tiers.jsonl`, so the training set is unchanged.
- **Evaluation.** `scripts/evaluate.py` uses the reported sampling settings, parsers and suites, and the SGLang server
  settings that finished the step-90 full test: its last 724 episodes (from 1,806 of 2,530) ran with them after the
  previous server configuration ran out of host memory. The other reported runs, including the base model's, used
  earlier server settings (fa4 attention, 64-96 concurrent episodes). These numbers have not been rerun with
  `evaluate.py`. Expect a rerun to give different numbers.
- **Training.** With the differences above, a rerun of `scripts/train.py` is a rerun of the recipe, not a replay of the
  reported run.

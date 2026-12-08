# MLE-grep: technical report

This report describes how MLE-grep was built and what the reported run achieved, in more detail than the
[README](../README.md). It covers the task, the dataset, the environment, the reward, the training recipe, the
evaluation protocol, every result we have, an error analysis and the limits. The generated result tables, the
step-by-step training history and the reproduction notes are in [RESULTS.md](RESULTS.md). This report cites them
rather than repeating every detail.

Every number below comes from a file in this repository or from the published evaluation outputs
(`scripts/download.py --groups results`). The source is given next to each table.

## Contents

1. [Summary](#1-summary)
2. [The task](#2-the-task)
3. [The dataset](#3-the-dataset)
4. [The environment](#4-the-environment)
5. [The reward](#5-the-reward)
6. [Training](#6-training)
7. [Evaluation protocol](#7-evaluation-protocol)
8. [Results](#8-results)
9. [Error analysis](#9-error-analysis)
10. [Limitations](#10-limitations)
11. [How we got here](#11-how-we-got-here)
12. [Reproducing](#12-reproducing)

## 1. Summary

The motivation is cost. Large models are billed by the token, and a coding agent can spend much of its budget
exploring the codebase. A small model trained only for that exploration can do it for a large model: if it finds the
code, the large model reads only the lines it returns; if it can't, it abstains and the large model searches itself.
We trained `IFM/K2-Horizon-3.7B` (a dense 3.7B-parameter model) to act as that code-search subagent. Given a question
about a repository, it searches with read-only tools for up to 15 turns. Then it submits the files and line ranges
that answer the question, or abstains. Training used reinforcement learning with a LoRA adapter (rank 64) for 90 steps
on one GPU. The questions and answer keys were mined from 18,295 merged pull requests in 42 repositories.

On all 2,530 test questions, which come from 6 repositories held out of training:

| Metric | Base | Step 90 | Paired difference [95% CI] |
|---|---:|---:|---:|
| Reward (`stage3_dense`, 0 to 1) | 0.343 | 0.407 | +0.065 [+0.053, +0.076] |
| File F1 | 0.411 | 0.480 | +0.069 [+0.056, +0.083] |
| Line F1 | 0.186 | 0.238 | +0.052 [+0.043, +0.061] |
| Ends with a submission or abstention | 82.1% | 96.1% | – |
| General capability (1,164 prompts) | 88.3% | 88.7% | +0.3 pp [−1.1, +1.8], p = 0.73 |

*Source: `scripts/report.py` on `results/k2_base` and `results/k2_step90`.*

The reward improves in all 6 test repositories, in every language with more than 50 test questions, and in all 6
question styles. In one of the 7 agent formats (`hermes`, 24 questions) the trained model scores lower; see §8.5.
The model remains well behind a commercial model (`gpt-6-luna`, 0.510 on the same questions in an earlier run).

## 2. The task

**The setting.** A large, expensive model delegates one question to the subagent and gets back spans to read. Each
answerable episode ends in one of three ways, and they cost the caller different amounts. Shares are of the 2,530
answerable test questions, `pi` format, 15 turns:

| Ending | Base | Step 90 | What the large model does next |
|---|---:|---:|---|
| Names at least one answer file | 62.7% | 71.5% | Reads the returned spans and skips most of its own search: the saving |
| Abstains, or runs out of turns | 18.9% | 7.9% | Searches on its own: the subagent's attempt is wasted, but nothing misleads it |
| Names only files that earn no credit | 18.5% | 20.6% | May act on them before noticing: the costly failure |

*Source: `results/{k2_base,k2_step90}/pi_full_test_t15.json`, per-episode `file_recall`, `abstained` and
`did_submit`.*

This is why the dataset has unanswerable questions (§3.7) and why the reward pays for abstaining only after a real
search (§5). The third row did not improve with training, and §9.1 breaks it down. Whole-agent savings were not
measured (§10).

An **episode** starts with a system prompt that names the tools, and a user message holding the repository name
and a question. The question is written as a developer or a parent agent would ask it, before anyone knows where
the code is. For example (test task `LMCache__LMCache-5803`):

> Trace how server-module plugin calls are dispatched for a specific client. Find where execution can preserve
> ordering with that client's store and retrieve operations.

Each **turn** is one model reply, and a reply can hold up to 8 tool calls, which run in parallel. The tools are
read-only: content search, file-name search, directory listing and file reading. Their names and argument shapes
depend on the agent **harness format** (§4). The episode ends when the model calls the submit tool or when the turn
budget runs out. A submission is a list of `(file, start line, end line)` spans. An empty list is an
**abstention**: a claim that the asked-for code does not exist.

The answer key is the code the pull request changed, at the commit before the change. Answerable tasks have 1.88
answer files and 3.88 answer spans on average (`data/processed/stats.json`).

## 3. The dataset

The dataset is published as [`nyamkhuu/MLE-grep`](https://huggingface.co/datasets/nyamkhuu/MLE-grep). This section
follows the pipeline in `src/mle_grep_data/` and `scripts/build_dataset.py` to `scripts/build_rl_dataset.py`.

![Bar chart of task counts at each pipeline stage: 41,693 merged PRs collected, 18,295 kept, split into 14,990 train, 775 validation and 2,530 test, then 7,209 attempted by the teacher, 6,674 with an answer file found, 3,017 tiered after the audit, and 3,437 in the RL training set with unanswerable tasks added.](figures/dataset_funnel.png)

### 3.1 Mining pull requests

For each of the 42 repositories in `configs/data/repos.yaml`, the collector fetches up to 1,000 merged pull
requests through the GitHub GraphQL API. Half of the target comes from PRs linked to an issue, and the rest from
the general stream of merged PRs. There is no date filter.

Each PR passes these filters (`sanitizer.py`, `diff_parser.py`, thresholds in `repos.yaml`):

- **Author and title:** bot authors are dropped, and so are low-signal titles (revert, backport, version bumps,
  dependency chores, release and merge commits).
- **Target files:** source files with an allowed extension (Python, C/C++/CUDA, Go, Rust, TypeScript/JavaScript,
  Java/Kotlin/Scala, YAML; `llm-d` also admits `.sh`), outside test, benchmark, example, docs, scripts, CI, vendored and dot directories, and
  not test, setup or lock files.
- **Size:** 1 to 6 target files that existed before the PR, and 3 to 250 changed lines in them. PRs that mostly add
  new files are dropped.
- **Base commit:** the first parent of the merge commit. For squash or rebase merges with 2 to 25 commits, it is the
  commit before the PR's own commits, used only when that diff touches exactly the PR's file count.

Of 41,693 PRs collected, 18,295 were kept (`data/processed/stats.json`). The main reasons for dropping a PR:

| Reason | PRs |
|---|---:|
| No target source files | 11,046 |
| Too many files | 3,302 |
| Too few changed lines | 2,231 |
| Bot author | 1,999 |
| Mostly new files | 1,898 |
| Too many changed lines | 1,393 |
| Query too short | 500 |
| Only new files | 440 |
| Low-signal title | 367 |
| Merge commit missing from the clone | 198 |
| Other | 24 |

### 3.2 Ground truth

`git diff -U0 -M <base> <merge>` gives the changed hunks. Added files are removed from the answer key, because the
agent cannot find code that does not exist yet; deleted and renamed files stay, at their old paths. Each hunk is
snapped with tree-sitter to the innermost enclosing function, or else to the enclosing class or other container
(`ast_spans.py`):

- container-only spans longer than 120 lines are clipped to the hunk ±15 lines;
- otherwise a top-level statement of at most 80 lines becomes a `<module>` span;
- otherwise a ±5-line window is used;
- YAML snaps to the top-level key block.

Overlapping spans are merged.

**Neutral files** are files related to the answer that the PR did not change: up to 20 one-hop imports of the
answer files, resolved at the base commit (`imports.py`), with 8.45 per task on average. The label audit (§3.5) can
add up to 4 more. Submitting a neutral file is neither credited nor penalized (§5).

### 3.3 Questions

The raw question is the linked issue's title and body (8,463 tasks), or else the PR's title and body (9,832
tasks), with test plans, checklists and footers removed (`sanitizer.py`). For 80% of tasks, chosen by a fixed hash,
the scrubber also masks GitHub file links, traceback paths and any repository file path. For PR-derived questions it
masks the names of the changed symbols too.

A language model (`gpt-6-luna`) then rewrote each question into 6 styles in one call (`paraphraser.py`):

| Style | What it reads like |
|---|---|
| `terse_ide` | 8 to 20 lowercase words, as typed into an IDE search box |
| `noisy_casual` | 10 to 28 telegraphic, casual words |
| `symptom_debug` | leads with the observed bug or symptom |
| `agent_handoff` | an imperative instruction from a parent agent |
| `feature_plan` | scopes a change someone is about to make |
| `arch_how` | "how does X work", with no bug framing |

The prompt asks for a pre-discovery question: no file paths, line numbers, issue numbers or URLs, and, for PRs, no
hindsight or internal symbol names. Externally visible signals such as error messages, flags and environment
variables are kept.

### 3.4 Splits

| Split | Tasks | Repositories | Rule |
|---|---:|---:|---|
| train | 14,990 | 36 | everything else |
| validation | 775 | 36 | newest 5% of each training repository by merge date |
| test | 2,530 | 6 | every task from the 6 `test_repos` |

The test repositories are SGLang (575 tasks), AIBrix (516), LMCache (431), scikit-learn (430), NIXL (315) and
tokenizers (263). `publisher.py` checks that no task or repository crosses between test and training, and that
validation tasks are not older than the training tasks of the same repository.

### 3.5 Label audit

Mined labels are noisy: a PR may fix two unrelated things, or a question may lose the detail that points to the
answer. A teacher model (`gpt-6.2-sol`, temperature 0.2) attempted 7,209 of the training tasks
(`data/rollouts/teacher_train.jsonl`). Tasks where it found no answer file, found under half of them, or submitted
files outside the answer key went to an auditor (`gpt-6.2-sol`, temperature 0). Its verdicts for the 6,338 audited
tasks (`data/denoised/audit.jsonl`):

| Verdict | Tasks | Effect |
|---|---:|---|
| `expand_neutral` | 4,046 | the extra files are valid context and are added as neutral files (at most 4) |
| `repair_query` | 1,320 | the answer is right but the question lost its scope; the auditor rewrites it (and may add up to 2 neutral files) |
| `drop_noisy` | 541 | bulk or multi-topic PR, a question about a non-code file, or an answer that needs hindsight |
| `valid_clean` | 431 | no change |

Deterministic checks back the auditor: promoted files must exist at the base commit, and a rewritten question must
be 15 to 650 characters long and must not leak an answer path or file name (`denoise.py`).

### 3.6 Difficulty tiers

A reference model (`gpt-6-luna`, temperature 0, `pi` format, 5 turns) attempted 3,022 training tasks that the
teacher had solved, with a span score of at least 0.45 at the time. The 3,017 of them that survived the audit were
tiered by the reference model's span score (`difficulty_tiers.py`). Applied today to the published denoised
labels, the same 0.45 rule would select 3,436 tasks, so this selection does not reproduce from the published files;
the frozen `data/tiers.jsonl` does.



| Tier | Reference span score | Tasks |
|---|---|---:|
| easy | ≥ 0.60 | 1,523 |
| medium | 0.30 to 0.60 | 1,130 |
| hard | < 0.30 | 364 |

The span score is `0.30·F1_file + 0.35·F1_span_hit + 0.35·F1_line` (`reward.py`). It is the metric the teacher
and reference runs are scored with, not the training reward.

### 3.7 Unanswerable and partial tasks

To teach abstention, so that a miss sends the caller back to its own search instead of to the wrong code, the
generators in `scripts/data/` write questions whose answer does not exist at the base commit. Each is checked by
ripgrep (the claimed identifiers have no hits) or by an LLM audit of the code.

| Level | How the question is built | Train | Test |
|---|---|---:|---:|
| L1-L2 | missing flags, classes, algorithms, backends; near-miss distractors | 360 | 64 |
| L3 | every named symbol exists, but not the asked-for behaviour or wiring | 169 | 28 |
| L4 | code added only by a PR at least 60 days later; real TODO or `NotImplementedError` stubs; gaps visible only across 2 to 3 connected files | 238 | 42 |
| L5 (partial) | one real task and one absent feature from the same commit, woven into one question | 102 | 18 |

The test suites draw on the test rows. `unans_64` holds 64 L1 to L4 questions, 9 to 12 per test repository.
`partial_18` holds the 18 L5 questions, 3 per test repository.

### 3.8 The RL training set

`scripts/build_rl_dataset.py` writes `data/rl/train.parquet` (3,437 rows):

- **3,017 answerable tasks:** every tiered task, which means the teacher scored a span score of at least 0.45
  and the label survived the audit.
- **420 unanswerable tasks:** 108 L1-L2, 126 L3 and 186 L4, spread across repositories. There is no L5 in training.

Each row also fixes:

- **Question style:** one of the 6 paraphrases, or the raw question with probability 0.10 when it was not
  scrubbed. Casual and terse styles get extra weight on medium and hard tasks.
- **Budgets:** a turn budget of 8, 10 or 12, a parallel-call cap of 4, 6 or 8, and, in about 63% of rows, a total-call cap of 24, 32 or 48.
- **Hints:** configured at 8% (directory hint) and 6% (neutral-file anchor), applied only when one can be built:
  6.1% and 2.4% of rows in the published set. Evaluation uses no hints.

The validation set `data/rl/val.parquet` has 112 rows: 98 answerable tasks from `val_100` and 14 unanswerable
ones, 16 per harness format, with 8 turns each.

## 4. The environment

`src/mle_grep_env` runs each episode against a checkout of the repository at the base commit, kept in `/dev/shm` so
tool calls stay fast. In the step-90 full test, checkouts and tool calls took 0.14% of episode time; model
generation took the rest. The tools cannot write.

Training rotates the 7 harness formats across tasks, so the model learns the job rather than one tool vocabulary
(`tool_schemas.py`):

| Format | Tools |
|---|---|
| `claude_code` | `Grep`, `Glob`, `Read`, `SubmitSpans` |
| `codex` | `grep_files`, `list_dir`, `read_file`, `finish` |
| `opencode` | `grep`, `glob`, `list`, `read`, `submit_results` |
| `swe_grep` | `grep`, `glob_files`, `list_dir`, `read_file`, `submit_spans` |
| `pi` | `grep`, `find`, `ls`, `read`, `submit_spans` |
| `hermes` | `search_files`, `list_dir`, `read_file`, `submit_answer` |
| `deepseek` | `grep`, `glob`, `read_file`, `submit_spans` |

Every format maps onto the same 5 internal operations: grep, glob, list, read and submit. Tool output is truncated:
search results to 25 lines or 1,800 characters, and a read to 65 lines or 2,800 characters per call, so the model
has to page through large files. A call to an unknown tool, a call with bad arguments, or a submission naming more
than 6 files counts as **malformed** and returns an error message instead of a result.

## 5. The reward

The training reward is the `stage3_dense` preset in `src/mle_grep_env/reward.py`.

**Read clipping.** A submitted line earns credit only if the model read it with a `read` call before submitting.
Precision still counts everything submitted, so guessing unread ranges lowers the score.

**Answerable tasks.** The reward is the mean of three parts:

```
reward = ( F2_file + F1_line + GT_read ) / 3
GT_read = 0.5 · (share of answer spans read and submitted)
        + 0.5 · (share of answer spans read at all)
```

![One step-90 answer from the worked example in §9.2, split into the three parts of the reward: file score 0.556 (one of two answer files, no wrong ones), line score 0.218, read score 0.625 (read 7 of 8 answer spans, submitted 3). Their mean, 0.47, is the reward.](figures/reward_example.png)

- `F2_file` weights file recall twice as much as precision.
- `F1_line` compares credited lines with answer lines.
- Neutral files are left out of both precision denominators.
- If no answer file is credited, the reward is `GT_read / 3`. This is the "dense" partial credit for having read
  the right code. The `stage3_simple` preset removes it and gives 0 unless a credited line overlaps the answer.
- Abstaining on an answerable task scores 0, and so does ending without a submission.

**Unanswerable tasks.** Abstaining scores 1/3, but only after at least 2 search or read calls, and not when a grep
returned hits that the model never read. Submitting spans scores 0.

The evaluation tables report the same reward. Every episode is rescored offline with both presets, so base and
trained numbers use one definition (`scripts/report.py`).

## 6. Training

The recipe is `configs/train/k2_horizon_3p7b_lora64.yaml`. It runs the settings that the reported run used for its
last segment (steps 71-90).

| Setting | Value |
|---|---|
| Base&nbsp;model | `IFM/K2-Horizon-3.7B`, bf16 |
| Adapter | LoRA r=64, α=128, on all 7 linear projections (q, k, v, o, gate, up, down) |
| Algorithm | veRL 0.9.1; GRPO advantages (reward normalized within each group of 8 rollouts); DAPO dynamic sampling, which drops groups whose 8 rewards are all equal |
| Loss | REINFORCE-style loss in bypass mode, with token-level importance sampling (threshold 2.0) and sequence-level rejection sampling against the rollout policy; clip 0.2 / 0.28; KL loss 0.01 (low-variance KL) |
| Batch | 16 tasks × 8 rollouts per step, one mini-batch |
| Optimizer | AdamW, lr 2.5e-5, 4 warmup steps, cosine decay over 120 steps to 10%, weight decay 0.01, gradient clip 1.0 |
| Rollouts | SGLang; T 0.7, top-p 0.90, top-k 40; at most 3,072 tokens per turn and 18,432 per episode; reasoning effort `medium` |
| Length | 90 steps of the 120-step schedule |
| Hardware | 1 × 96 GB RTX PRO 6000 Blackwell |
| Validation | every 10 steps on the 112-task validation set, 4 samples per task at T 0.6 |

The training loop, end to end:

![One training step: 16 questions drawn by the curriculum, 8 tries each served by SGLang in 7 agent formats, episodes in read-only checkouts with 8 to 12 turns, a stage3_dense reward per episode, groups whose 8 rewards are all equal dropped, then a GRPO update of the LoRA that compares each try with its group's average, and the next step.](figures/training_loop.svg)

**Curriculum.** The sampler draws each batch from the tiers in fixed proportions per step range:

| Steps | Easy | Medium | Hard | Unanswerable |
|---|---:|---:|---:|---:|
| 1-25 | 90% | – | – | 10% |
| 26-60 | 45% | 45% | – | 10% |
| 61-90 | 22.5% | 40.5% | 27% | 10% |

![Stacked bars of the tier mix per phase: steps 1-25 are 90% easy, steps 26-60 are 45% easy and 45% medium, steps 61-90 are 22.5% easy, 40.5% medium and 27% hard; every phase has 10% unanswerable tasks.](figures/curriculum.png)

**Checkpoint choice.** Step 90 had the best validation score: answerable mean@4 of 0.311, against 0.162 for the
base model. The base model's step-0 validation used an fp8 KV cache and every later validation used bf16, so that
gap is not a clean comparison. Training continued to step 120. Steps 99, 111 and 120, and a weight average of
steps 90, 99, 111 and 120, were no better on the smaller suites ([RESULTS.md](RESULTS.md#training-history)).

**Training curves.** The run printed its metrics to the console, and the logs that survive are partial: the rollout
analyzer's per-step summary for steps 71-120, the veRL log of steps 91-120 and the validation outputs at steps
80-120. Steps 1-70 and the validation points at steps 0-70 were recovered from a monitoring session that printed
the analyzer's tables and the validation results as the run went. Each recovered point matches a line printed during
the run, and the overall reward recomputed from those tables matches the logged reward to 0.0001 wherever both
exist. `data/runs/stage3_k2_horizon/README.md` lists where each step comes from. Malformed-call and no-submit counts
are missing for steps 60-70.

Four times a branch went wrong and the run went back to an earlier checkpoint: steps 11-28 collapsed into
repetitive text (back to step 10), steps 41-59 at temperature 1.0 became unstable (back to step 40), steps 71-83
with 1,536 tokens per turn regressed (back to step 70, then 3,072 tokens per turn), and steps 91-100 drifted (back
to step 90, then KL loss 0.025). §11.3 tells the first three in detail. The curves follow the line that produced
step 90. Where a validation point or rollout summary of an abandoned branch survives, it is drawn in orange.

![Two panels over steps 0-120. Top: training reward per step, between about 0.3 and 0.6, rising in each curriculum phase and dropping when harder tasks are added at steps 26 and 61. Bottom: validation reward on 98 answerable tasks, 0.162 at step 0, 0.256 at step 10, 0.307 at step 50, then between 0.296 and 0.311 to step 120, with step 90 at 0.311; rolled-back branches at steps 20, 50, 80 and 100 score 0.238-0.293.](figures/training_curve.png)

Validation reward on the 98 answerable tasks went from 0.162 at step 0 to 0.256 at step 10, then rose slowly to
0.307 at step 50. Part of the first jump may be measurement: step 0 used an fp8 KV cache and the later points bf16.
From step 50 to 120 it stayed between 0.296 and 0.311. Step 90 is the highest, but paired over the same tasks its
lead is within noise against steps 80 (+0.013, 95% CI −0.006 to +0.032), 110 (+0.010, −0.008 to +0.029) and 120
(+0.015, −0.006 to +0.035), and against the rerun's step 100 (+0.015, −0.005 to +0.036). Only the first try at step
100 is clearly worse (+0.028, +0.009 to +0.049). The 30 steps after step 90 did not raise it.

Training reward tracks the curriculum more than the model: it rises within each phase and drops when harder tasks
are added at steps 26 and 61. Each step has only 16 tasks, between 0 and 4 of them unanswerable, so single steps are
noisy.

![Four panels over steps 1-120: answerable file F1 rising from about 0.56 to 0.7 in phase 1, dipping when each harder phase starts and recovering; line F1 between about 0.25 and 0.4 with the same pattern; malformed tool calls per episode between about 0.05 and 0.19 up to step 90 and about 0.22 after it; episodes that never submitted falling from about 30% in the first steps to under 2% by step 45.](figures/training_behavior.png)

The clearest change in the training rollouts is that the model learned to finish. Episodes that ended without a
submission fell from 29% over steps 1-5 to 1.7% over steps 41-59. File F1 on answerable training tasks rose from
0.56 (steps 1-5) to 0.67 (steps 21-25), then held at about 0.6-0.7 as harder tasks came in. Malformed tool calls per
episode moved between 0.10 and 0.15 (averages over steps 1-5, 21-25, 51-59, 71-80 and 81-90) and reached 0.22 over
steps 101-120, after the released checkpoint.

**The reported run was not a single clean launch.** It ran in 5 resumed segments, with changes between them to the
optimizer, learning rate, KL loss, attention backend, KV cache type, loss form, sampling settings and per-turn
token cap. The learning-rate schedule restarted at step 11. [RESULTS.md](RESULTS.md#training-history) lists every
change. Rerunning the config reproduces the recipe, not the run.

## 7. Evaluation protocol

`scripts/evaluate.py` serves a model with SGLang and runs the suites below. Both models were evaluated with the same
settings: T 0.6, top-p 0.95, reasoning effort `medium`, at most 3,072 tokens per turn, no hints, and the
`stage3_dense` reward.

| Suite | Tasks | Format | Turns | What it measures |
|---|---:|---|---:|---|
| `pi_full_test_t15` | 2,530 | `pi` | 15 | main result: all test tasks |
| `pi_test500_t5` | 500 | `pi` | 5 | 500 test tasks, 83-84 per repository, under a tight budget |
| `paired_24x7` | 24&nbsp;×&nbsp;7 | all 7 | 15 | the same 24 test tasks in every harness format |
| `unans_64` | 64 | `pi` | 15 | unanswerable questions: does it search, then abstain? |
| `partial_18` | 18 | `pi` | 15 | questions where one of two asked-for features exists |
| `capability` | 1,164 | – | – | GSM8K 400, MMLU 400, IFEval 200, HumanEval 164; T 0, `medium` effort |

**Statistics.** Differences are paired over the same tasks. Confidence intervals are percentile bootstrap 95% CIs
(10,000 resamples, seed 42). Capability uses exact McNemar tests. Win/loss/tie counts compare the two models'
rewards task by task.

## 8. Results

### 8.1 Held-out test set

All 2,530 test tasks, `pi` format, 15 turns (`results/*/pi_full_test_t15.json`):

| Model | Reward | `stage3_simple` | File F1 | Line F1 | GT read | Submit | Abstain | Turns | Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 0.343 | 0.312 | 0.411 | 0.186 | 0.519 | 82.1% | 1.0% | 13.35 | 22.96 |
| Step 90 | 0.407 | 0.375 | 0.480 | 0.238 | 0.548 | 96.1% | 4.0% | 12.87 | 24.09 |

"Submit" counts every episode that ended with a submit call, abstentions included. Every test task is answerable,
so all abstentions here are false.

| Paired difference | Delta [95% CI] | Wins / losses / ties |
|---|---:|---:|
| Reward | +0.065 [+0.053, +0.076] | 1,213 / 783 / 534 |
| `stage3_simple` reward | +0.063 [+0.052, +0.074] | 1,111 / 698 / 721 |
| File F1 | +0.069 [+0.056, +0.083] | 819 / 480 / 1,231 |
| Line F1 | +0.052 [+0.043, +0.061] | 1,073 / 736 / 721 |

![Histogram of the per-question change in reward. 1,213 questions got better, 783 got worse and 534 did not change; most changes are small, but both tails reach large values.](figures/gain_spread.png)

The average gain hides a lot of movement: the trained model is better on 1,213 questions and worse on 783.

The gain does not depend on the dense partial credit: the stricter `stage3_simple` score rises by about the same
amount. Every localization metric moves the same way:

![Before and after values of seven metrics. All improve: file precision +0.078, file F1 +0.069, reward +0.065, file recall +0.065, span-hit F1 +0.054, line F1 +0.052, answer spans read +0.029.](figures/metrics_overview.png)

File precision gains most (0.398 to 0.476), ahead of file recall (0.512 to 0.577): the trained model names fewer
wrong files as well as more right ones. The share of answer spans it reads at all moves least (+0.029).

The trained model makes slightly more tool calls per episode (24.1 against 23.0) in fewer turns (12.9 against
13.4), so it batches more calls into each turn.

### 8.2 By repository and answer size

All 6 test repositories improve (reward / file F1 / line F1):

<details><summary>Table: reward, file F1 and line F1 per repository</summary>

| Repository | Tasks | Base | Step 90 | Reward delta |
|---|---:|---|---|---:|
| LMCache/LMCache | 431 | 0.350 / 0.413 / 0.191 | 0.405 / 0.473 / 0.241 | +0.054 |
| ai-dynamo/nixl | 315 | 0.355 / 0.388 / 0.204 | 0.417 / 0.454 / 0.258 | +0.062 |
| huggingface/tokenizers | 263 | 0.315 / 0.367 / 0.173 | 0.374 / 0.437 / 0.216 | +0.059 |
| scikit-learn/scikit-learn | 430 | 0.448 / 0.587 / 0.224 | 0.511 / 0.658 / 0.281 | +0.063 |
| sgl-project/sglang | 575 | 0.253 / 0.320 / 0.116 | 0.326 / 0.395 / 0.170 | +0.073 |
| vllm-project/aibrix | 516 | 0.356 / 0.398 / 0.225 | 0.425 / 0.470 / 0.275 | +0.069 |

</details>

![Before and after reward for each of the 6 test repositories](figures/per_repo_score.png)

Questions whose answer spans more files are harder for both models, but the gain holds at every size:

![Reward by number of answer files. 1 file 0.409 to 0.479, 2 files 0.321 to 0.389, 3 files 0.258 to 0.313, 4 to 6 files 0.201 to 0.248.](figures/per_answer_files.png)

### 8.3 By language

Language of the answer files (`by_language` in `pi_full_test_t15.json`). Rows with fewer than 50 tasks are
too small to read much into:

![Before and after reward per language with at least 50 test questions. All six improve, from +0.04 for C to +0.07 for Go and C++.](figures/per_language.png)

<details><summary>Table: reward and submit rate per language</summary>

| Language | Tasks | Base | Step 90 | Delta | Submit, base → step 90 |
|---|---:|---:|---:|---:|---|
| Python | 1,513 | 0.344 | 0.408 | +0.064 | 82.0% → 96.4% |
| Go | 369 | 0.382 | 0.456 | +0.074 | 85.1% → 97.6% |
| C++ | 264 | 0.357 | 0.429 | +0.073 | 82.6% → 96.6% |
| Rust | 244 | 0.325 | 0.374 | +0.049 | 81.1% → 94.7% |
| YAML | 67 | 0.217 | 0.272 | +0.055 | 82.1% → 94.0% |
| C | 55 | 0.265 | 0.303 | +0.039 | 72.7% → 90.9% |
| TSX, TypeScript, JavaScript | 18 | 0.201 | 0.299 | +0.098 | too few tasks to read |

</details>

### 8.4 By question style

![Before and after reward for the six question styles. All improve; agent hand-off questions gain most (+0.09) and terse IDE queries least (+0.04).](figures/per_style.png)

<details><summary>Table: reward per question style</summary>

| Style | Tasks | Base | Step 90 | Delta |
|---|---:|---:|---:|---:|
| `agent_handoff` | 410 | 0.359 | 0.449 | +0.091 |
| `arch_how` | 443 | 0.328 | 0.410 | +0.082 |
| `feature_plan` | 395 | 0.358 | 0.422 | +0.064 |
| `noisy_casual` | 440 | 0.343 | 0.403 | +0.060 |
| `symptom_debug` | 416 | 0.352 | 0.402 | +0.050 |
| `terse_ide` | 426 | 0.319 | 0.360 | +0.041 |

</details>

The largest gains are on the hand-off style, the one a parent agent would send, and on "how does X work"
questions. Terse IDE-style queries improve least.

### 8.5 By harness format

The same 24 test tasks in each of the 7 formats (`results/*/paired_24x7.json`). Each cell has only 24 episodes,
and these differences have no confidence intervals:

![Before and after reward for each of the 7 agent formats on 24 questions each. Six improve; the hermes format drops by 0.05.](figures/per_harness.png)

| Format | Base | Step 90 | Delta | Submit, base → step 90 |
|---|---:|---:|---:|---|
| `opencode` | 0.301 | 0.397 | +0.095 | 75.0% → 95.8% |
| `codex` | 0.346 | 0.403 | +0.057 | 83.3% → 95.8% |
| `claude_code` | 0.354 | 0.409 | +0.055 | 83.3% → 100% |
| `deepseek` | 0.341 | 0.369 | +0.028 | 91.7% → 95.8% |
| `pi` | 0.391 | 0.415 | +0.024 | 83.3% → 100% |
| `swe_grep` | 0.418 | 0.433 | +0.015 | 95.8% → 91.7% |
| `hermes` | 0.416 | 0.366 | −0.049 | 91.7% → 91.7% |
| All 168 | 0.367 | 0.399 | +0.032 | |

Six formats improve and `hermes` gets worse. The trained model also made more malformed calls in `deepseek`,
`hermes` and `swe_grep` (3 of 24 episodes each, against 0 for the base model). `hermes` is the only format whose
search tool takes a `target` argument to switch between content and file-name search, but we have not tested
whether that explains the drop.

### 8.6 Under a tight turn budget

500 test tasks, 83-84 from each repository, with only 5 turns (`pi_test500_t5`):

![How each episode ended, before and after training, with 5 and 15 turns. After training almost no episode runs out of turns, but false not-found answers rise to 11% with 5 turns.](figures/episode_endings.png)

| Model | Reward | Submit | Line F1 |
|---|---:|---:|---:|
| Base | 0.140 | 51.6% | 0.078 |
| Step 90 | 0.246 | 97.6% | 0.140 |

The paired difference is +0.106 [+0.081, +0.131], with 207 wins, 68 losses and 225 ties. The base model fails to
submit in about half of these episodes, so we think most of the gain here is the trained model submitting within
the budget. Part of that 97.6% is false abstention, though: on these answerable tasks step 90 abstains in 11.2% of
episodes, against 1.8% for the base model.

The 15-turn full test shows when episodes finish. Both models hold most answers until late, and many submit on the
last turn. The trained model has finished more often by every turn from 9 on (50% against 33% by turn 14), and it
stalls far less often on the last turn:

![Cumulative share of episodes that have submitted by each turn. Both curves stay low until turn 8; by turn 14 the trained model is at 50% against 33%, and after turn 15 at 96% against 82%.](figures/finish_by_turn.png)

### 8.7 Unanswerable and partial questions

| Set | Metric | Base | Step 90 |
|---|---|---:|---:|
| `unans_64` | abstains | 29.7% | 43.8% |
| `unans_64` | reward | 0.083 | 0.125 |
| `partial_18` | reward | 0.148 | 0.315 |
| `partial_18` | file F1 | 0.147 | 0.337 |
| `partial_18` | line F1 | 0.069 | 0.190 |

The trained model abstains more often when the code is missing. Not every abstention earns credit: the reward
requires a real search first (§5), and 0.125 × 3 means 24 of the 64 tasks were credited. Its false-abstention rate on
the answerable test set rose from 1.0% to 4.0% (§8.1). Two commercial models abstain far more on `unans_64`,
`gpt-6.1-terra` 79.7% and `gpt-6.2-sol` 81.3%, while `gpt-6-luna` abstains less, 20.3% (earlier runs, not
published).

On `partial_18` the trained model more than doubles its reward. It submits more often (61.1% → 88.9%), and its
file F1 on the half of the question that does exist rises from 0.147 to 0.337.

### 8.8 General capability

1,164 prompts at T 0 (`results/*/capability.json`, `scripts/eval/capability.py`):

![Accuracy per general test before and after training; changes range from -1.8 to +2.5 points and none is significant.](figures/capability.png)

| Suite | Prompts | Base | Step 90 | Delta | McNemar p |
|---|---:|---:|---:|---:|---:|
| GSM8K | 400 | 96.0% | 96.0% | +0.0 pp | 1.000 |
| MMLU | 400 | 81.5% | 82.0% | +0.5 pp | 0.860 |
| IFEval | 200 | 83.5% | 86.0% | +2.5 pp | 0.332 |
| HumanEval | 164 | 92.1% | 90.2% | −1.8 pp | 0.607 |
| All (micro) | 1,164 | 88.32% | 88.66% | +0.34 pp [−1.12, +1.81] | 0.731 |

No change is significant. No tool-call markup leaked into plain answers (0 before and after), and truncated answers
fell from 0.60% to 0.34%. This shows no measurable loss on these four suites. It does not show that nothing changed.

### 8.9 Reference: commercial models

Commercial models on the same 2,530 tasks and `pi` harness, scored the same way. These come from earlier runs and
are not part of the published results:

![Bar chart of average reward at 15 turns: base 0.343, trained 0.407, gpt-6-luna 0.510 from an earlier run.](figures/frontier.png)

| Model | Turns | Reward |
|---|---:|---:|
| `gpt-6-luna` | 15 | 0.510 |
| `gpt-6-luna` | 5 | 0.453 |
| `gpt-6.1-terra` | 5 | 0.487 |
| `gpt-6.2-sol` | 5 | 0.507 |
| K2-Horizon-3.7B step 90 | 15 | 0.407 |
| K2-Horizon-3.7B step 90, reasoning effort `low` | 15 | 0.390 |

With reasoning effort `low`, step 90 spends about 1.6× less model time per episode (120 s against 197 s) and loses 0.018 of reward.

## 9. Error analysis

### 9.1 Where step 90 still fails

Selected outcomes of the 2,530 step-90 test episodes. The rows overlap and don't add up to 2,530:

| Outcome | Episodes |
|---|---:|
| Exact file match (file F1 = 1) | 504 (19.9%) |
| Submitted, but no named file earned credit (file F1 = 0) | 521 (20.6%) |
| Right file, wrong lines (file F1 > 0, line F1 = 0) | 157 (6.2%) |
| False abstention | 101 (4.0%) |
| No submission (97 hit the turn limit, 1 made no tool call) | 98 (3.9%) |
| At least one malformed call | 286 (11.3%) |

The biggest failure is a submission whose files earn no credit, in about one episode in five. In 493 of the 521 the
files are simply wrong. In 15 the model named an answer file but had not read the lines it submitted there, and in 13 it
named only neutral files. Line accuracy is
the weakest metric: even when it names the right file, its ranges are often too wide or in the wrong place.

### 9.2 A worked example

Task `LMCache__LMCache-5803` (the question in §2), `pi` format, from `paired_24x7`. The pull request changed 7
files. The answer key keeps the two source files, `lmcache/v1/multiprocess/ext_server_module.py` and
`lmcache/v1/multiprocess/transport/base.py`; its docs, `.proto` and test changes are filtered out (§3.1). There are
14 neutral files.

![Turn-by-turn strip for both models on this task. The base model opens only unrelated files and runs out of turns; step 90 opens an answer file on turn 2 and submits on turn 15.](figures/example_timeline.png)

| Turn | Base model | Step 90 |
|---|---|---|
| 1 | `ls .`; lists every `.py` file | searches for `server-module` |
| 2 | greps for `plugin` | reads `ext_server_module.py` (answer) and a protocol file |
| 3-5 | greps for `dispatch`; reads `cache_controller/` and the vLLM integration | reads further into `ext_server_module.py` |
| 6-14 | reads lookup clients, `manager.py`, `plugin/`, more of `cache_controller/`, the SGLang integration | reads `transport/base.py` (answer), then `affinity_pool.py`, `request_handler.py` and the transport client and server |
| 15 | still reading; the turn budget ends with no submission | submits 4 spans in 3 files |
| Reward | 0 | 0.47 |

The base model followed the generic word "plugin" into an unrelated subsystem. Step 90 searched for the distinctive
term in the question and reached an answer file on turn 2.

Step 90's submission is still imperfect. It named one of the two answer files and left out `transport/base.py`,
which it had read. Its other two files are neutral, so they cost nothing. Line F1 is 0.22. Its file precision is 1.0
and recall 0.5, so F2_file is 0.56, and the reward is (0.556 + 0.218 + 0.625) / 3 = 0.47. The GT-read term is 0.625: it
read 7 of the 8 answer spans and submitted 3 of them, so 0.5 · 3/8 + 0.5 · 7/8.

This task was chosen because the gain is large, not because it is typical. Over the 8 runs of this question (7
harness formats, plus the separate full-test run), step 90 always submitted and scored 0.25 to 0.59. The base model
scored 0 in 5 of the 8, but beat step 90 in `opencode` (0.52 against 0.41).

## 10. Limitations

- **The savings were not measured.** The motivation is cheaper exploration for a large model (§2), but every result
  here scores the subagent alone. We have not run it inside an agent with a large model, so there are no numbers
  for tokens, cost or time saved, or for how often the caller would redo the search.
- **One training run, in resumed segments.** There is a single seed, and settings changed between segments
  (§6). We have no estimate of run-to-run variance.
- **Evaluation conditions were not identical.** The step-90 full test finished its last 724 episodes on different
  SGLang server settings, after the first configuration ran out of host memory. The base model's runs used earlier
  settings. None of the published numbers has been rerun with the committed `scripts/evaluate.py`.
- **Unpinned packages and model revision.** flashinfer, ray, transformers, torchao, peft and accelerate were not
  pinned, and neither was the base-model revision. The base weights in the step-90 checkpoint match revision
  `364e884e`.
- **Commercial-model numbers are not published.** They come from earlier runs; only the 15-turn `gpt-6-luna` run
  uses the same turn budget as the main result.
- **Small side suites.** `paired_24x7` has 24 tasks per format, `unans_64` 64 and `partial_18` 18. Their
  differences have wide uncertainty, and only `pi_test500_t5` has a CI.
- **Labels are mined, not hand-checked.** The answer key is what one PR changed. Other correct answers exist, and
  only the training set went through the label audit; the test set did not.
- **Training curves are partly reconstructed.** Steps 1-70 and the validation points at steps 0-70 come from a
  monitoring session's printed tables, not from saved log files (§6), and these files are not part of the published
  downloads. Steps 99, 111 and 120 were only evaluated on an earlier evaluation setup, so they are not plotted
  against the published step-90 numbers.
- **One base model.** The recipe was only run on K2-Horizon-3.7B. Other models are supported by the config but
  untested here.

## 11. How we got here

The recipe in §5-§6 is the end of six days of work, from Nov 26 to Dec 1, 2026. This section tells how the project
got there: a first base model that never learned much, a switch of model, a training run that broke and how it was
repaired, and five versions of the reward. Sources: the experiment log removed in commit `71f8025` of the private development history
(`git show 71f8025^:docs/EXPERIMENT_DESIGN.md` there), the run folders under `data/runs/` and the monitoring session that
ran the experiments.

### 11.1 Four days on Gemma-4-E4B

**Choosing it.** A zero-shot shootout of six models of at most 5B parameters, on 60 test tasks in the `pi` format
with 15 turns, picked `google/gemma-4-E4B-it` with thinking on. It had the best file F1 (0.397) and submitted an
answer every time. `Qwen/Qwen3.5-4B` had a higher score (0.255 against 0.205) but submitted only 68% of the time.
K2-Horizon was not in this shootout.

**Recipes tried.** Over the next four days Gemma was trained three ways:

- **RL with full fine-tuning**, 90 steps. This was the strongest Gemma model: file F1 0.413 on the 2,530 test tasks.
- **Distillation, then RL** (LoRA r=64). A copy of Gemma fine-tuned on `gpt-6.2-sol` transcripts acted as a teacher
  for 10 steps of on-policy distillation, followed by 80 steps of RL with the calibrated reward of §11.4. It reached
  file F1 0.355, below the plain fine-tune, because the reward made it timid (§11.4).
- **The Stage 3 recipe** (the reward and environment rules later used for K2), in three runs. Run 1, without a KL loss,
  collapsed into word salad around steps 57-63. Run 2, with KL loss 0.015, was flat by step 20. Run 3, from the
  untrained model, ran 50 steps and was stopped: answerable validation reward went 0.094 (step 0), 0.122 (step 30, its
  best), 0.094 (step 50).

**Why Run 3 couldn't learn.** About 79% of its answerable episodes scored exactly 0, and 40-46% of the groups of 8
rollouts had identical rewards, so GRPO had nothing to compare (`data/runs/stage3_gemma4_pilot`). Gemma rarely read
the code that answered the question: 13.9% of answer spans on the validation tasks.

![Gemma's last run, steps 1-50: the share of answers scoring exactly 0 stays between about 70% and 85% (mean 79%), and the share of questions where all 8 attempts scored the same stays around 30-50% (mean 41%).](figures/gemma_signal.png)

### 11.2 Switching to K2-Horizon-3.7B

On Nov 30 the plan changed twice: first to Qwen3.5-4B, with a curriculum and partial credit to give the model easier
wins, then, before any Qwen run, to `IFM/K2-Horizon-3.7B`, on the judgement that it was the stronger model. No
task evaluation of K2 was run before the switch. The measurements afterwards bore it out:

- **On the 98 answerable validation tasks**, untrained K2 read 33.8% of answer spans against Gemma's 13.9%, and its
  line F1 was 0.081 against 0.036. File F1 was the same (0.22). Gemma was sampled once per task at temperature 0
  and K2 four times, so this is a rough comparison.
- **On all 2,530 test tasks, rescored with the training reward**, untrained K2 scores 0.343, above every Gemma
  checkpoint (best: 0.267). Older Gemma records lack two fields that the replay fills with a more generous value, and
  Gemma was run at temperature 0 and K2 at 0.6, so treat the gap as approximate.
- **On HumanEval** (the same 164 problems), untrained K2 scores 92.1% and untrained Gemma 85.4%.

![Bar chart of average reward on the 2,530 test tasks: Gemma untrained 0.187, Gemma distilled + RL 0.225, Gemma RL full fine-tune 0.267, K2 untrained 0.343, K2 trained 0.407.](figures/model_switch.png)

### 11.3 The K2 run broke after step 10, and how it was repaired

**The failure.** To speed up the first steps, the KL loss was switched off, the learning rate raised from 2e-5 to
5e-5 and the batch halved to 16 tasks. Rollouts ran in SGLang with an fp8 KV cache, the optimizer was 8-bit
AdamW, and the loss clipped against the rollout engine's log-probabilities with no correction for differences
between the two engines. Steps 1-10 looked healthy. Then, from about step 15:

| Mean per step (range) | Steps 7-15, first try | Steps 22-26, first try | Steps 22-26, after the restart |
|---|---:|---:|---:|
| Answerable training reward | 0.53 (0.45-0.62) | 0.36 (0.31-0.42) | 0.45 (0.35-0.55) |
| Episodes without a submission | 8% (5-12%) | 28% (21-36%) | 5% (3-8%) |
| Answerable file F1 | 0.69 (0.60-0.81) | 0.48 (0.40-0.54) | 0.63 (0.57-0.66) |
| Malformed tool calls per episode | 0.12 (0.07-0.16) | 0.23 (0.13-0.36) | 0.16 (0.08-0.27) |

Gibberish inside the thinking blocks went from 0 rollouts at step 10 to 1, 4 and 24 at steps 15, 20 and 25, and the
model began inventing tool names: calls to tools that don't exist went from 3 per 128 episodes at step 10 to 32 at
step 22 and 37 at step 25. Validation at step 20 fell to 0.238, from 0.256 at step 10. (The maximum response length
was also raised at step 20, which muddies steps 21-26.) Steps 1-26 come from
`data/runs/stage3_k2_horizon/train_collapse_steps1_28.jsonl`; the run was stopped at step 28.

![Four panels over steps 1-28. Steps 1-10 are shared. On the first try (fp8 cache, no KL loss), answerable reward falls to 0.31-0.42 over steps 22-26, episodes without a submission rise to 21-36%, and file F1 drops to 0.40-0.54; after the restart from step 10 the same steps stay at 0.35-0.55 reward and 3-8% without a submission. Calls to tools that don't exist on the first try: 3 at step 10, 15 at step 15, 32 at step 22, 37 at step 25.](figures/k2_collapse.png)

**Two suspects.** The first diagnosis blamed the missing KL loss and the higher learning rate, the same mix that had
collapsed Gemma's Run 1. The second was numerical: the training engine (FSDP, bf16) and the rollout engine (SGLang)
compute slightly different probabilities for the same tokens, and an fp8 KV cache widens that gap. To measure it, both
engines scored the same 36,517 tokens from four validation episodes (untrained weights):

| Rollout engine compared with the training engine | Mean abs. log-prob difference | Tokens off by more than 1 | Mean signed difference |
|---|---:|---:|---:|
| flashinfer attention, fp8 KV cache (what the run used) | 0.255 | 6.1% | −0.0148 |
| flashinfer attention, bf16 KV cache | 0.200 | 4.3% | −0.0065 |
| fa4 attention, bf16 KV cache | 0.200 | 4.3% | −0.0020 |

The fp8 cache made the mismatch larger, and more one-sided, than bf16 on the same attention kernel. But bf16 alone
was already far from exact: the same model in bf16 with and without `torch.compile` differs by a similar 0.199.

**The fix: change everything at once.** The run went back to step 10 with:

- fa4 attention and a bf16 KV cache;
- a correction for the remaining mismatch: token-level importance weights capped at 2.0, and rejection of whole
  sequences whose rollout and training probabilities disagree too much. veRL silently skipped both in its "bypass"
  mode, so the run switched to the decoupled loss until step 20, and back to bypass mode with a REINFORCE-style loss
  (and the correction working) from step 21;
- KL loss 0.01, learning rate 2.5e-5, and fp32 AdamW instead of 8-bit.

At step 11 the policy's measured drift from the rollout policy (`ppo_kl`) fell from 0.004-0.005 on steps 1-10 to
−0.0003, the share of clipped tokens from 1.4-1.9% to 0.02%, and the training/rollout perplexity ratio was 1.0035. The
monitor found no gibberish in the 1,408 training rollouts of steps 11-20 (its check was later found to miss some
cases), and validation rose from 0.256 (step 10) to 0.277 (step 20, against 0.238 on the first try) and 0.284 (step
40).

What this does not show is which change mattered. Four changes landed together and none was tested alone. The
precision mismatch was real and measured; so was the missing KL loss, and Gemma's Run 3 had trained 50 steps without
word salad on an fp8 KV cache, but with a KL loss.

**Two later breaks.** Both show in §6's validation curve as rolled-back points.

- *Steps 41-59: sampling temperature 1.0.* Rollout perplexity crept up from step 15 (2.0) to step 40 (3.6), then ran
  away (5.5 at step 50, 92.8 at step 59), and word salad reached 34% of training rollouts. This time the two engines
  agreed closely (perplexity ratio 1.005-1.008), so it was not a precision problem: sampling at temperature 1.0 with
  top-p 0.95 and no top-k over a 250k-token vocabulary picked too many junk tokens. Rolled back to step 40 with
  temperature 0.7, top-p 0.90 and top-k 40, rollout perplexity stayed at 1.28-1.31 for the next ten steps.
- *Steps 71-83: a 1,536-token turn cap.* Thinking grew longer under RL (+46% in characters). When a turn hit the cap
  inside a thinking block, no tool call was parsed and the episode ended with reward 0. Validation fell from 0.283
  (step 70) to 0.266 (step 80, combined). Rolled back to step 70 with a 3,072-token cap.

![Rollout perplexity on a log scale, steps 11-70. At temperature 1.0 it rises from about 2 at step 11 to 3.6 at step 40, then on the rolled-back branch to 5.5 at step 50 and 92.8 at step 59, with word salad in 7%, 19% and 34% of rollouts at steps 45, 54 and 59. After the rollback to temperature 0.7 it stays between 1.28 and 1.44 through step 70.](figures/k2_temperature.png)

### 11.4 How the reward changed

The reward went through five designs in five days. Each change came from a measured failure, not from taste.
[REWARD_EXPERIMENTS.md](REWARD_EXPERIMENTS.md) logs every candidate in full, with the numbers that decided it.

| When | Reward | What it paid for | Why it changed |
|---|---|---|---|
| Nov&nbsp;26 | `span_score` + bonuses and penalties | `0.30·F1_file + 0.35·F1_span_hit + 0.35·F1_line`, a bonus for reading answer code, a per-turn penalty | A turn penalty of 0.03 a turn (up to 0.15) could cancel the whole 0.15 reading bonus, and the early runs gamed it. Cut to 0.005 a turn after 4 free turns |
| Nov&nbsp;27 | Calibrated "router" reward, 26 settings | the above plus a stated confidence scored by a Brier term, penalties for wrong files, unread files, duplicate calls and low-confidence guesses, and graded credit for abstaining | The model became too timid (below) |
| Nov&nbsp;28 | Candidates v4-v6, then zero-weight formulas | F2 instead of F1, recall at 10 files, line precision, a turn-speed factor | Tuned on the test set, so at risk of overfitting it; the speed factor turned out to be a measurement artefact |
| Nov&nbsp;28 | `stage3_simple` | `(F2_file + F1_line + GT_read)/3`, 0 unless a read, submitted line hits; 1/3 for abstaining after a real search | Too sparse: most episodes of a weak model score exactly 0 |
| Nov&nbsp;30 | `stage3_dense` (used for the K2 run) | `stage3_simple` plus half credit for reading answer code even when the submission misses | Kept for the K2 run |

**The calibrated reward made the model timid.** Stage 2b of the Gemma work trained with a softened version of the
26-setting reward: smaller penalties for wrong and unread files, a weaker confidence term, and a small cost instead of
a bonus for abstaining on a question with an answer. Its first settings had made abstaining win outright. On the 2,530
test questions it reached file F1 0.355, below the 0.413 of a plain full fine-tune (Step 90) trained on the first
reward. Breaking the gap down showed the model searched *better* (it read answer code on 1,122 tasks against 1,043)
but then threw the finds away: it abstained on 13.0% of answerable questions, 78 times after reading the answer, and
named 1.63 files per answer against 2.41. Abstention alone accounted for about 5.3 of the 5.8-point gap. The stacked
penalties had made "submit nothing" or "submit one safe file" the best bet. The validation checks during training show
how fast it happened: within 10 steps the model went from abstaining on 16% of answerable questions to 42%.

![Gemma Stage 2b validation, every 10 steps: abstention on answerable questions jumps from 16% at step 0 to 42% at step 10 and is still 36% at step 80; file F1 drops from 0.33 to 0.24 and ends at 0.31.](figures/stage2b_timidity.png)

**An offline reward auditor.** Instead of spending GPU time on each idea, the next rewards were tested on saved
transcripts: all 2,530 test episodes of six models (three commercial models, untrained Gemma and two trained
Gemma checkpoints) plus 64 unanswerable questions. Rescoring them takes seconds on a CPU. A candidate reward had
to pass four checks:

1. **Ranking.** It should rank stronger searchers higher: the three commercial models above the trained 4B models,
   and those above the untrained one, overall and within every repository, answer size, difficulty tier, question
   style and major language (26 slices).
2. **Learning signal.** Within each group of rollouts for one question, the reward should correlate with file F1
   and recall, and an abstention should almost never outscore a real partial find ("abstention flips").
3. **Predicted optimum.** The closed-form optimum of KL-regularised RL, reweighting the saved rollouts by
   `exp(reward / β)`, predicts what training would converge to. For the 26-setting reward it predicted 12.5%
   answerable abstentions and 1.53 files per answer; the real Stage 2b model had 13.0% and 1.63.
4. **Pairwise rules on real episodes.** Submitting the answer beats reading it and abstaining; finding both answer
   files plus one extra beats finding one of two; reading the answer and missing beats not reading it; abstaining on
   an unanswerable question beats guessing.

The 26-setting reward failed the first check badly. With its first settings it scored `gpt-6.2-sol`, the strongest
searcher, lowest of all six models (−0.245, below untrained Gemma at −0.183), because the wrong-file penalty made up
45% of the within-group reward variance. The softened version that trained Stage 2b still put `gpt-6.2-sol` fourth,
behind the Gemma full fine-tune. Rescoring the same transcripts with the final reward puts all six in order:

![Mean reward of six models under three rewards. First 26-setting version: gpt-6.2-sol last at -0.245 and gpt-6-luna first. Softened version: gpt-6.2-sol fourth at 0.105, behind the Gemma full fine-tune. Final stage3_simple: gpt-6.2-sol 0.499, gpt-6.1-terra 0.478, gpt-6-luna 0.430, Gemma full fine-tune 0.241, Stage 2b 0.180, untrained Gemma 0.153.](figures/reward_ranking.png)

The 26-setting scores were recomputed with the auditor as it was before the cleanup
(`git show 15da4ba^:scripts/optimize_reward_offline.py` in the private development history); it fills in a confidence for models that did not state
one. The commercial models here ran with 5 turns, the Gemma models with 15.

**From F1 to the final form.** F1 punishes one extra file as much as one missing file, so on a two-file question,
finding one file scores higher than finding both plus three neighbours. F2 weights recall more and still punishes
dumping 10-20 files. Later candidates added recall at 10 files, line precision and a turn-speed factor (v4-v6). Two
problems stopped that line: the weights had been tuned on the test set, and the speed factor only looked useful
because one commercial model had been run with 15 turns and the others with 5. The fix was to search only
zero-weight formulas (plain means of 2-4 terms), compare models at equal turn budgets, and require the ranking to
hold on three separate splits: the test set, the 775 validation questions (36 other repositories) and 675 training
questions every model saw with the same wording.

**Adversarial audits.** Three audits in a row then looked for ways to game the candidates. They found nine
problems, among them:

- On questions the small model can't solve, a wrong answer that had *read* the right file out-scored an honest
  abstention, so training would reward bluffing.
- Paying a full 1.0 for abstaining on unanswerable questions, when answerable questions average 0.2-0.3 for a 4B
  model, let "always abstain" beat the untrained model.
- A Brier confidence penalty costs something on every uncertain submission and nothing on an abstention, so it taxes
  trying.
- Submitting a whole file as the line range (`1-1650`) scored 83% of a precise answer. Gemma Step 90 was already
  doing this.

The fixes moved rules out of the reward and into the environment, where they can't be traded off: a submitted
line must have been shown by an earlier `read`, a submission may name at most 6 files, and abstaining on an
unanswerable question pays 1/3, only after at least two real search calls. F1 replaced F2 on lines, which made a tight
answer beat a 195-line dump. The confidence term was dropped.

**The frozen reward still ranks models correctly.** `stage3_simple` scores the commercial models in the order
`gpt-6.2-sol` 0.499 > `gpt-6.1-terra` 0.478 > `gpt-6-luna` 0.430 on the test set (5 turns each), keeps that order on
the 775 validation questions, and ranks the Gemma checkpoints Step 90 0.241 > Stage 2b 0.180 > untrained 0.153.

**Why the dense version.** `stage3_simple` pays nothing unless a submitted line overlaps the answer. For Gemma's
Stage 3 runs that meant about 79% of answerable episodes scored 0, and many groups had no reward differences to learn
from (§11.1). `stage3_dense` gives half of the `GT_read` credit for reading answer code even when the submission
misses. Five variants were replayed on saved test runs first. The blend chosen raised the share of untrained-Gemma
test episodes with any reward from 30.0% to 42.9% (mean 0.153 to 0.187) and kept the ranking of all six models.

![Share of test episodes with any reward, strict reward against partial credit: untrained Gemma 30.0% to 42.9%, Gemma Stage 2b +16.4 points, Gemma full fine-tune +11.1, untrained K2 +7.5, gpt-6-luna +8.5, gpt-6.1-terra +4.4, gpt-6.2-sol +3.4.](figures/partial_credit.png)

The worry was that the model would learn to read and not answer. On K2 that did not happen: among episodes with a
positive reward, the share with zero line F1 fell from 23.8% at step 0 to 22.6% at step 10 and 18.9% at step 20.

## 12. Reproducing

- **Rebuild every results table** from the published evaluation outputs, on CPU:

  ```bash
  uv run scripts/download.py --groups results
  uv run scripts/report.py --base results/k2_base --model results/k2_step90
  ```

- **The data scripts** reproduce byte for byte from the published LLM outputs, except for 8 tasks whose
  reference score changes, 7 of which change tier ([RESULTS.md](RESULTS.md#reproducing)).
- **Training and evaluation:** see the README's [appendix](../README.md#appendix-rebuild-it).

The breakdowns in §8.3 to §8.5 and §8.7 are read directly from the `by_language`, `by_query_style`, `by_harness`
and `overall` fields of the same result files. Every figure is drawn by `scripts/tools/make_figures.py` from the same files.

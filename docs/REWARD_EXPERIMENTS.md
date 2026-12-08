# Reward experiments

This is the full log of the reward designs I tried for MLE-grep, in the order I tried them, with the numbers that
decided each one. [REPORT.md](REPORT.md) §11.4 is the short version. The longer record is an internal
experiment log (`docs/EXPERIMENT_DESIGN.md`, §10), and this page is a cleaned-up account of it. That log, the old
scripts and the commit hashes cited below live in the project's private development history, not in the
public MLE-grep repository.

The setting, in one paragraph: a small model (first `google/gemma-4-E4B-it`, later `IFM/K2-Horizon-3.7B`) gets a
question about a codebase, searches it with tools (`grep`, `read`, `glob`, ...), and then submits the files and line
ranges that answer it, or abstains (submits nothing) when the answer isn't there. The point is cost: a cheap model
does the searching for an expensive one, and an abstention hands the search back. The model is trained with RL, so
the reward decides what it learns.

## Terms used below

- **Answer key.** Each question comes with the files and line ranges ("spans") that answer it. Some questions are
  *unanswerable* on purpose: the feature they ask about doesn't exist in that version of the code.
- **Precision, recall, F1, F2.** Precision is the share of what the model submitted that is in the answer key.
  Recall is the share of the answer key the model submitted. F1 weights the two equally. F2 weights recall more
  (formally, as if recall were twice as important). I compute these over files, over spans ("span hit": did a
  submitted range overlap an answer span) and over individual lines.
- **`GT_read`.** The share of answer spans the model actually opened with a `read` call before submitting. It
  measures whether the model looked at the right code, separately from what it submitted.
- **`span_score`.** The first reward's quality score: `0.30·F1_file + 0.35·F1_span_hit + 0.35·F1_line`.
- **GRPO.** The RL method used here. For each question the model answers several times (a "group" of rollouts,
  8 in most runs), and each answer is pushed up or down by how much better or worse it scored than the group's
  average. A reward only teaches something when answers in the same group score differently.
- **Brier term.** A penalty `(c − y)²` for a stated confidence `c` that misses the actual outcome `y`.
- **The models.** Three commercial models served as reference searchers: `gpt-6.2-sol` (the strongest),
  `gpt-6.1-terra` and `gpt-6-luna`. The Gemma checkpoints are: *untrained Gemma*; *Gemma Step 90 (full fine-tune)*,
  90 steps of RL with the first reward; and *Gemma Stage 2b*, a LoRA model (a small set of added weights trained
  on top of a frozen model) distilled from a teacher for 10 steps and then trained for 80 steps of RL with the
  calibrated reward below. *Stage 3* is the name of the final recipe, the reward and environment rules that the
  K2 model was trained with.
- **Test set.** 2,530 answerable questions from 6 repositories never used for training. Unless a section says
  otherwise, the commercial models ran with at most 5 turns and the Gemma models with 15.

## Timeline

All dates are 2026. Most of the work happened on Nov 28, in one long day with the offline auditor.

| Date | Reward | Idea in one line | Verdict |
|---|---|---|---|
| Nov&nbsp;26 | `span_score` + bonuses and penalties | F1 over files, spans and lines, plus a bonus for reading answer code and a per-turn penalty | Replaced. Gemma Step 90 was trained with it; it gave no credit for abstaining |
| Nov&nbsp;27 | Calibrated "router" reward, 26 settings | Add a stated confidence scored by a Brier term, penalties for wrong and unread files, and credit for abstaining | Replaced the same day: with its first settings, abstaining beat real partial answers |
| Nov&nbsp;27 | The same reward, softened | Smaller penalties, a weaker confidence term, a small cost for abstaining when there is an answer | Replaced: Gemma Stage 2b trained on it and became timid |
| Nov&nbsp;28 | v4 (F2) | F2 instead of F1, a verified-reading term, no penalties | Replaced: still ranked `gpt-6-luna` above `gpt-6.2-sol` in half the repositories |
| Nov&nbsp;28 | v5 (recall at 10 files) | Recall, capped at 10 files, instead of F-scores | Replaced by v6 |
| Nov&nbsp;28 | v6 (speed factor) | Add line precision and a bonus for finishing in 5 turns or fewer | Dropped: weights tuned on the test set, and the speed bonus was an artefact of unequal turn limits |
| Nov&nbsp;28 | Zero-weight formulas (Z1-Z14, S1-S14) | Plain averages of 2-4 terms, no tuned weights, checked on three separate data splits | Replaced: the adversarial audits found ways to game them |
| Nov&nbsp;28 | Confidence wager (`U1_v2`) | Quality score plus a small bet on the model's own confidence | Dropped about an hour later, to keep the training setup simple |
| Nov&nbsp;28 | `stage3_simple` | `(F2_file + F1_line + GT_read) / 3`, zero unless a read, submitted line hits the answer | Kept as the strict evaluation reward; too sparse to train a weak model on |
| Nov&nbsp;30 | `stage3_dense` | `stage3_simple` plus partial credit for reading answer code even when the submission misses | Kept. The K2 model was trained with it |

## 1. The first reward paid for overlap, and its turn penalty could be gamed

The first reward (Nov 26) scored a submission by its `span_score`, added a bonus of up to 0.15 for the share of
answer spans the model had read, and subtracted small penalties for extra turns, duplicate calls and malformed calls.
The total was clipped to [0, 1].

The first plan charged 0.03 per turn (`git show 9246af5:plan.md`), up to 0.15. That could cancel the whole
reading bonus, and the early Gemma runs gamed it, so I stopped them. I cut the penalty to 0.005 a turn after 4
free turns, capped at 0.03, during those runs and before the first commit, so the repo history starts with the
fixed version (`git show 9246af5:src/gh_grep_env/reward.py`). The early runs' logs are not published.

The same day I also added a variant for short, fast searches: F0.5 instead of F1 (favouring precision), no reading
bonus and no turn penalty (commit `5b2b934`). I have no recorded result for it.

Gemma Step 90 (full fine-tune) was trained with this reward. It became the strongest Gemma model: file F1 0.413 on
the test set. But the reward gave no credit for abstaining, which the cost argument needs.

## 2. The calibrated "router" reward added confidence and abstention

To make the model useful as a cheap first pass, it has to say when it is unsure, so a router can pass the
question to a large model. On Nov 27 I designed a reward for that. The submit tool gained two fields: a
`confidence` between 0 and 1 (how complete and precise the submitted spans are), and a short `note` for the large
model. The reward had three branches:

- **No submission (timeout):** −0.15, minus the small per-turn, duplicate-call and malformed-call penalties of §1
  ("shaping" below).
- **Abstention (`spans=[]`):** credit for abstaining (1.0 on an unanswerable question, 0.10 on an answerable one),
  scaled by an "effort gate" that pays nothing for quitting after one call and full credit after 4 or more search
  calls, minus a Brier term on the stated confidence.
- **A real submission:** `span_score`, minus a Brier term on the confidence, minus 0.18 per wrong file (up to 0.72),
  minus 0.15 per submitted file the model never read (up to 0.60), minus 0.10 for naming 2+ files at very low
  confidence.

In compact form, for a submission:

```
R = span_score − 0.35·(c − y)² − min(0.72, 0.18·wrong_files) − min(0.60, 0.15·unread_files)
    − 0.10·[files ≥ 2 and c < 0.15] − shaping
```

Here `c` is the stated confidence and `y` the target: `span_score` with each F1 converted to an overlap ratio,
`F1 / (2 − F1)`, so that finding 1 of 2 files counts as 0.50 rather than 0.67. The reward was clipped to [−1, 1].
The old log counts 26 settings in all.

**The simulation looked good.** Before training I tested it in two ways (the report is local data, not in the
public repo; the simulator is `git show 15da4ba^:scripts/simulate_stage2b_reward.py`):

- **Simulated policies.** 5,000 synthetic questions, groups of 8, one honest policy against 14 cheating ones (quit
  on turn 1, bluff with high confidence, spam guessed files at zero confidence, pad line ranges, time out, and so
  on). The honest policy beat all 14. Seven loopholes were found and closed on the way, for example: clipping the
  reward at 0 made an honest abstention, a turn-1 quit and a 5-file spam all score the same.
- **A real model.** Five rounds of prompt changes with `gpt-6-luna` on 32 tasks (16 answerable, 16 unanswerable),
  all rescored under the final settings. Abstention on unanswerable questions rose from 25% to 93.75%, the Brier
  score fell from 0.363 to 0.072, and wrong files per answer fell from 1.125 to 0.562.

What the simulation missed: its policies were hand-made and accurate (they found the full answer with fixed
probabilities: 0.85, 0.48 and 0.16 by difficulty). A real small model is far noisier, and that is where the
penalties bit.

## 3. The calibrated reward made the model timid

On the distilled Gemma model's own rollouts, the first settings (0.10 for abstaining on an answerable question,
a 0.35 Brier weight, 0.18 per wrong file) made abstaining beat the model's partial finds. So the run that
became Gemma Stage 2b used a softened version (commit `4f08df7`, Nov 27):

| Setting | First version | Softened |
|---|---|---|
| Credit for abstaining on an answerable question | +0.10 | −0.05 (more negative with less search) |
| Brier weight | 0.35 | 0.15 |
| Confidence target | overlap ratio | `span_score` |
| Penalty per wrong file / unread file | 0.18 / 0.15 | 0.05 / 0.05 |
| Penalty per duplicate call | 0.02 | 0.01 |

The KL loss (a penalty for drifting from the untrained model) was also switched off, because it had cut the
model's parallel tool calls from 1.92 to 1.04 per turn.

It still went wrong. On the 2,530 test questions Gemma Stage 2b reached file F1 0.355, below the 0.413 of Gemma
Step 90. Breaking the gap down:

| | Gemma Stage 2b | Gemma Step 90 |
|---|---:|---:|
| File F1 | 0.355 | 0.413 |
| Share of answer spans read (`GT_read`) | 0.254 | 0.224 |
| Tasks where it read an answer span | 1,122 | 1,043 |
| Precision when it submitted | 0.448 | 0.429 |
| Abstained on an answerable question | 13.0% | 0.0% |
| ...after reading the answer | 78 | 1 |
| Files per answer | 1.63 | 2.41 |

The calibrated model searched *better* and was more precise when it answered, then threw the finds away. Abstention
alone cost about 5.3 of the 5.8-point gap. The stacked penalties had made "submit nothing" or "submit one safe file"
the best bet. Validation during training shows how fast it happened: within 10 steps, abstention on answerable
questions went from 16% to 42%.

![Gemma Stage 2b validation, every 10 steps: abstention on answerable questions jumps from 16% at step 0 to 42% at step 10 and is still 36% at step 80; file F1 drops from 0.33 to 0.24 and ends at 0.31.](figures/stage2b_timidity.png)

## 4. An offline auditor tests a reward in seconds, without a GPU

Training is the expensive way to find out a reward is wrong. After the post-mortem I wrote an auditor that rescores
saved transcripts instead: all 2,530 test episodes of six models (the three commercial models, untrained Gemma,
Gemma Step 90 and Gemma Stage 2b) plus 64 unanswerable questions for seven models. A full pass takes about 9 seconds
on a CPU. A candidate reward had to pass four checks:

1. **Ranking.** It should rank stronger searchers higher: `gpt-6.2-sol` > `gpt-6.1-terra` > `gpt-6-luna` > Gemma
   Step 90 > Gemma Stage 2b > untrained Gemma. Later I required this within every repository, answer size,
   difficulty tier, question style and major language: 26 slices in all.
2. **Learning signal.** Within each group of answers to one question, the reward should rise with file F1 and
   recall, and an abstention should almost never outscore a real partial find (file F1 ≥ 0.25). I call such a case
   an *abstention flip*.
3. **Predicted end point.** RL with a KL penalty has a closed-form optimum: reweight the saved answers by
   `exp(reward / β)`, where β is the strength of the KL penalty (0.10 here). This predicts where training would
   end up, without training.
4. **Pairwise rules on real episodes.** Submitting the answer beats reading it and abstaining (68 real pairs).
   Finding both answer files plus one extra beats finding one of two (29). Reading the answer and missing beats
   not reading it (104). Abstaining on an unanswerable question beats guessing.

The third check explained Stage 2b after the fact. For the first 26-setting version it predicted 12.5% answerable
abstentions and 1.53 files per answer. The real model had 13.0% and 1.63.

The first check was worse. The 26-setting reward put the best searcher at the bottom:

| Model | 26 settings, first version | 26 settings, softened | `stage3_simple` (final) |
|---|---:|---:|---:|
| `gpt-6.2-sol` | **−0.245** | 0.105 | 0.499 |
| `gpt-6.1-terra` | −0.192 | 0.164 | 0.478 |
| `gpt-6-luna` | 0.089 | 0.292 | 0.430 |
| Gemma Step 90 | −0.121 | 0.129 | 0.241 |
| Gemma Stage 2b | −0.131 | 0.061 | 0.180 |
| untrained Gemma | −0.183 | 0.024 | 0.153 |

All six models ran with the same tools on the same 2,530 questions; here `gpt-6-luna` is its 5-turn run. The
variance shares and flip rate below come from the old log, whose pool used `gpt-6-luna`'s 15-turn run. With the
first settings, the wrong-file penalty made up 45% of the reward's variance within groups, more than the 37% from
actually finding the answer, so `gpt-6.2-sol`, which names 5-6 files per answer, scored below untrained Gemma. The
softened version still put Gemma Step 90 above `gpt-6.2-sol`, and 7.85% of comparisons were abstention flips.

![Mean reward of six models under three rewards, as in the table above.](figures/reward_ranking.png)

The old scores come from the auditor as it was before a later cleanup
(`git show 15da4ba^:scripts/optimize_reward_offline.py`). It fills in a confidence for models that did not state one.

## 5. F2 fixed the file trade-off, but not the ranking of models (v4)

Next question: why did F1 rank `gpt-6-luna` above `gpt-6.2-sol`? Because F1 punishes one extra file as much as
one missing file. On a two-file question, finding 1 of 2 files with nothing extra scores 0.667, and finding both
plus three neighbours scores 0.571. For a search helper, the second answer is clearly the better one. F2 turns that
around: both files plus 1-3 extra score 0.909, 0.833 and 0.769, one of two scores 0.556, and dumping 10-20 files
still loses (0.500 and 0.333).

v4 dropped every penalty and moved the reading rule into the environment:

```
R_answerable   = max( 0.40·F2_file + 0.30·F2_span
                        + 0.30·[all files found and precision ≥ 0.20]·GT_read,
                      0.12·GT_read )
R_unanswerable = 1 if abstained else 0
```

Abstaining on an answerable question scores 0. A timeout or malformed call scores −0.10.

On the learning-signal checks v4 was a clear step up:

| Reward | Abstention flips (6 models / Gemma only) | Submit > read and abstain | 2 found + 1 extra > 1 of 2 | Read and miss > not read |
|---|---:|---:|---:|---:|
| 26 settings, first version | 48.6% / 37.4% | 75.0% | 72.4% | 42.3% |
| 26 settings, softened | 7.85% / 2.64% | 98.5% | 86.2% | 44.2% |
| v4 | 0.05% / 0.19% | 100% | 100% | 99.0% |

The ranking still failed. Overall `gpt-6-luna` scored 0.513 to `gpt-6.2-sol`'s 0.507, and `gpt-6.2-sol` beat
`gpt-6.1-terra` in only 3 of 6 repositories. On single-file questions, where the commercial models all find the
file, `gpt-6-luna` won because the other two named 5-6 files. (In §5-§7 the `gpt-6-luna` numbers come from its
15-turn run; see §7 for why that matters.)

## 6. Recall at 10 files and a speed factor sharpened the ranking, on the wrong data (v5, v6)

`gpt-6.2-sol` beat the others on file and span recall in 5 of 6 repositories, but F2 still charged it for naming
5-7 files, which fit easily in a large model's context. **v5** replaced F-scores with recall, capped at 10 files,
and scaled the score by how much of the answer the model had read:

```
R = max( (0.40·R_file + 0.45·R_span + 0.15·F1_span)
           · min(1, 10 / n_files) · (0.75 + 0.25·GT_read),
         0.12·GT_read )
```

It ranked all six models in order overall (`gpt-6.2-sol` 0.619 > `gpt-6.1-terra` 0.601 > `gpt-6-luna` 0.534 >
Gemma Step 90 0.315 > Gemma Stage 2b 0.220 > untrained Gemma 0.187) and in 25 of 26 slices.

I then measured new properties of the saved transcripts. Ranking metrics (MRR and NDCG, which reward putting
the right file first in the list) barely separated
`gpt-6.2-sol` from `gpt-6.1-terra`. Three things did: tighter line ranges (line precision 0.319 against 0.278),
reading more of the answer (`GT_read` 0.629 against 0.570), and fewer turns (`gpt-6.2-sol` and `gpt-6.1-terra`
used about 4.9 turns, `gpt-6-luna` 7.0). **v6** put all three in:

```
R = max( (0.30·R_file + 0.50·R_span + 0.20·P_line)
           · min(1, 10 / n_files) · (0.50 + 0.50·GT_read)
           · max(0.75, 1 − 0.04·max(0, turns − 5)),
         0.12·GT_read )
```

v6 ranked the six models in order in all 26 slices, with a wider gap at the top (`gpt-6.2-sol` 0.546 >
`gpt-6.1-terra` 0.517 > `gpt-6-luna` 0.455 > Gemma Step 90 0.243 > Gemma Stage 2b 0.182 > untrained Gemma 0.153).

## 7. That line stopped: tuned on the test set, and the speed bonus was an artefact

Two problems ended v4-v6.

**The weights were tuned on the test set.** By v6 the formula had about nine hand-picked constants, each chosen
by looking at how the six models ranked on the 2,530 test questions. A reward picked that way may only fit those
questions, and it makes the test set useless as a final check.

**The speed bonus measured the turn limit, not the model.** Checking that every model had seen the same prompts
(it had: 0 mismatches in 2,530), I found the auditor had loaded `gpt-6-luna`'s 15-turn run, while
`gpt-6.2-sol` and `gpt-6.1-terra` had run with at most 5 turns. Of course `gpt-6-luna` used more turns. Its
5-turn run averages 4.52 turns, and with it file F1 drops from 0.571 to 0.556. The speed factor was dropped, and
from here on every comparison uses equal turn budgets.

## 8. Formulas with no tuned weights did almost as well (Z1-Z14)

To remove the tuning, I tried only plain averages of 2-4 standard terms, with no weights to pick, and moved two
rules out of the reward into the environment: at most 10 files per submission, and a file must be read before it
can be submitted. Some of the 13 candidates (out of 26 slices where `gpt-6.2-sol` > `gpt-6.1-terra` > `gpt-6-luna` >
the Gemma models must hold):

| Candidate | Formula | Slices in order |
|---|---|---:|
| Z1 | `mean(F2_file, F2_span)` | 14 / 26 |
| Z3 | `mean(R_file, R_span)` | 19 / 26 |
| Z7 | `mean(R_file, R_span) · mean(1, GT_read)` | 25 / 26 |
| Z13 | `mean(R_file, R_span, F2_span) · mean(1, GT_read)` | 22 / 26 |

This table uses `gpt-6-luna`'s 15-turn run. With its 5-turn run, Z13 scored `gpt-6.2-sol` 0.545 > `gpt-6.1-terra`
0.524 > `gpt-6-luna` 0.427 > Gemma Step 90 0.249, with the top three in order in 25 of 26 slices.

Swapping span F2 for line precision gave **Z14** = `mean(R_file, R_span, P_line) · mean(1, GT_read)`, which put
the three commercial models in order in all 26 slices. I also tried a small bonus for parallel tool calls
(`0.85 + 0.15·min(1, calls_per_turn / 5)`, not counting duplicate or failed calls), which put all six models in
order in all 26 slices. It carried a risk, since the model could learn to farm cheap calls, and the next round
removed it along with every other constant.

## 9. The ranking had to hold on three separate splits

The test set had now been looked at too often, so I required every candidate to rank the commercial models the
same way on two more splits, all run at 5 turns:

- **Validation:** 775 questions from 36 repositories, none shared with the test set.
- **Training:** 675 questions from the two training repositories that all three commercial models had answered
  completely, with identical wording. (In those repositories, 87 questions had been reworded after
  `gpt-6.2-sol` ran, and on them its file F1 was 0.316 against 0.72-0.77 for the others. Those were excluded.)

| Reward | Test (2,530) | Validation (775) | Training (675) | In order on all 3? |
|---|---|---|---|---|
| File F1 | 0.501 / 0.499 / 0.556 | 0.465 / 0.481 / 0.519 | 0.682 / 0.682 / 0.759 | 0 of 3 |
| Z13 | 0.545 / 0.524 / 0.427 | 0.540 / 0.525 / 0.436 | 0.672 / 0.674 / 0.587 | 2 of 3 |
| Z14 | 0.511 / 0.480 / 0.425 | 0.499 / 0.482 / 0.416 | 0.630 / 0.623 / 0.572 | 3 of 3 |

Each cell is `gpt-6.2-sol` / `gpt-6.1-terra` / `gpt-6-luna`. Plain file F1 never ranks them in order: it prefers
`gpt-6-luna`'s short answers on every split.

**More turns help search, and F1 hides it.** On a 100-question validation subset I ran the commercial models at 5
and at 10 turns. With 10 turns, all three read much more of the answer (`GT_read` +16.1 to +18.8 points) and
found more of it (span recall +4.7 to +7.7 points). File F1 *fell* for all three (−1.2 to −4.3 points), because
they submitted more context files. The read-verified rewards rose (+3.1 to +8.2 points). From then on the plan was
to train with 8-10 turns rather than 5-6.

**The simplest version (S1-S14).** Finally I dropped every remaining multiplier and tried 14 one-line averages
on all three splits. The best was **S11** = `(R_file + R_span + P_line + GT_read) / 4`: all six models in order
in all 26 test slices, `gpt-6.2-sol` ahead of `gpt-6.1-terra` by 0.036 (test), 0.026 (validation) and 0.010
(training), no abstention flips, and 96 of 96 "read and miss beats not read" pairs. It had zero tuned weights.

## 10. Adversarial audits found nine ways to game the reward

Ranking real models correctly is not enough: RL will find any shortcut the reward leaves open. Three audits in a
row looked for them and found nine problems. The main ones:

1. **Bluffing paid.** On questions the small model can't solve, a wrong answer that had *read* the answer file
   still collected `GT_read / 4`. In such groups, under S11, bluffing got a positive push (+0.191) and honest
   abstention a negative one (−0.633).
2. **Read-and-quit paid.** Paying `GT_read` on abstentions too let "read all 4 answer files, then abstain"
   (+0.250) beat a verified 1-of-4 answer (+0.237).
3. **Recall could be stuffed.** Submitting 8-10 candidate files with one right one scored 87-88% of a precise
   1-file answer.
4. **Abstaining was overpaid.** Paying 1.0 for abstaining on an unanswerable question, when answerable questions
   average 0.2-0.3 for a small model, let "always abstain" (0.2000) beat untrained Gemma (0.1987) on a mix of 80%
   answerable and 20% unanswerable questions.
5. **A Brier penalty taxes trying.** Even at the best possible stated confidence, `−λ·(c − y)²` (λ is its
   weight) costs something on every uncertain submission and nothing on an abstention with confidence 0.
6. **Whole-file spans.** Submitting a whole file as the line range (`1-1650`) scored 0.850, 83% of a precise
   answer. Gemma Step 90 was already doing this.
7. **An abstention shortcut at step 0.** Simulating an untrained model that abstains whenever its confidence is
   low, tripling its abstentions (11.3% to 31.4%) cost 4.1 points of file F1 and still *raised* its reward
   (0.1540 to 0.1622) at an abstention credit of 0.50.

The other two were smaller: the confidence target had to be 0 on every abstention, and partial answers at high
confidence could score below an abstention.

**The fixes moved rules out of the reward and into the environment,** where the model can't trade them off
against something else:

- A submitted line earns credit only if an earlier `read` call showed that exact line. Reading lines 1-10 and
  submitting 95-96 doesn't count, and neither does reading and submitting in the same turn.
- A submission may name at most 6 files (down from 10; 6 is the most answer files in the training set).
- Abstaining on an unanswerable question pays 1/3, and only after at least 2 real search calls (errors, `ls .` and
  repeated calls don't count), and not when a `grep` returned hits the model never read.
- `GT_read` counts only answer spans that were both read and submitted.
- Line F1 replaced line F2, so a tight answer beats a long dump.

**A confidence wager, briefly.** One version kept the router idea as a small bet: `R = Q + 0.05·(2·c·y − c²)`,
where `Q` is the quality score, `c` the stated confidence and `y` is 1 only when the answer passes a strict quality
bar. Unlike a Brier penalty, its best case is positive, so it doesn't tax trying. I froze it, then dropped it about
an hour later to keep the next stage simple: without the confidence term, the plain `submit(spans)` tool that
Gemma Step 90 already used works unchanged, and there is no need to compare a run with the bet against one
without. Confidence can still be calibrated separately later.

## 11. The frozen reward, `stage3_simple`, has no tuned weights and still ranks models correctly

The reward I froze on the evening of Nov 28:

```
answerable:    R = (F2_file + F1_line + GT_read) / 3
                   and 0 unless a read, submitted line overlaps the answer
unanswerable:  R = 1/3 for abstaining after a real search, else 0
timeout:       R = −0.10 (the current code scores it 0)
```

Three variants were compared before freezing it:

| Variant | `gpt-6.2-sol` − `gpt-6.1-terra` (test / val 775 / val 100 at 10 turns) | Tight answer vs 195-line dump |
|---|---|---|
| A: `(F2_file + F2_line + GT_read)/3`, 0 if no file found | +0.015 / +0.009 / 0.000 (fails) | dump wins |
| C: as A, 0 unless a line hits | +0.017 / +0.015 / +0.005 | dump wins |
| D (frozen): `(F2_file + F1_line + GT_read_submitted)/3`, 0 unless a line hits | +0.021 / +0.014 / +0.002 | tight answer wins |

Rescored with the current code:

- **Commercial models, test set, 5 turns:** `gpt-6.2-sol` 0.499 > `gpt-6.1-terra` 0.478 > `gpt-6-luna` 0.430.
  The same order holds on the 775 validation questions (0.489 > 0.475 > 0.419).
- **Gemma checkpoints, test set, 15 turns:** Gemma Step 90 0.241 > Gemma Stage 2b 0.180 > untrained Gemma 0.153.
- **64 unanswerable questions, 15 turns:** `gpt-6.2-sol` 0.2656 (79.7% earned the abstention credit) >
  `gpt-6.1-terra` 0.2604 (78.1%) > `gpt-6-luna` 0.1094 (32.8%), tied with Gemma Stage 2b 0.1094 > untrained Gemma
  0.0677 > Gemma Step 90 0.0469.

## 12. `stage3_dense` gave partial credit for reading, so a weak model could learn

`stage3_simple` pays nothing unless a submitted line overlaps the answer. For a weak model that is too sparse.
In Gemma's runs with the Stage 3 recipe, about 79% of answerable episodes scored exactly 0, and 40-46% of groups had
all 8 answers scoring the same, so GRPO had nothing to compare (REPORT.md §11.1).

`stage3_dense` (Nov 30) keeps everything else and adds partial credit for reading the answer:

```
GT_read = 0.5 · (share of answer spans read and submitted)
        + 0.5 · (share of answer spans read at all)
R       = (F2_file + F1_line + GT_read) / 3
          (just GT_read / 3 when no answer file is credited)
```

Five variants were replayed on saved test runs first. The chosen blend raised the share of untrained-Gemma test
episodes with any reward from 30.0% to 42.9% (mean 0.153 to 0.187) and kept all six models in order:

| Model | `stage3_simple` | `stage3_dense` |
|---|---:|---:|
| `gpt-6.2-sol` | 0.499 | 0.507 |
| `gpt-6.1-terra` | 0.478 | 0.487 |
| `gpt-6-luna` | 0.430 | 0.453 |
| Gemma Step 90 | 0.241 | 0.267 |
| Gemma Stage 2b | 0.180 | 0.225 |
| untrained Gemma | 0.153 | 0.187 |

![Share of test episodes with any reward, strict reward against partial credit, for seven models.](figures/partial_credit.png)

The risk was that the model would learn to read and never answer. On K2 that did not happen: among episodes with a
positive reward, the share with zero line F1 fell from 23.8% at step 0 to 22.6% at step 10 and 18.9% at step 20.
The K2 model trained with `stage3_dense` scores 0.407 on the test set, up from 0.343 untrained
([RESULTS.md](RESULTS.md)).

## What I took from it

- In the calibrated reward, the penalties meant to stop exploits made doing less the best bet. Moving those rules
  into the environment removed that trade-off.
- A simulator with hand-made policies can't stand in for real, noisy rollouts. Rescoring saved transcripts can,
  and it is cheap enough to run on every idea.
- A reward should rank known-good searchers above known-weak ones before it is used to train anything, and the check
  has to use equal turn budgets and data it wasn't tuned on.

## Where the code and data are

- [`src/mle_grep_env/reward.py`](../src/mle_grep_env/reward.py): the current reward, with the presets
  `stage3_simple` and `stage3_dense` (the default).
- [`src/mle_grep_env/replay.py`](../src/mle_grep_env/replay.py) (`mle_grep_env.replay`): rescores saved episodes under
  any preset, which is how the tables above that use the current rewards were made.
- The old auditor with all the candidates from §4-§10:
  `git show 15da4ba^:scripts/optimize_reward_offline.py`. The calibrated reward simulator:
  `git show 15da4ba^:scripts/simulate_stage2b_reward.py`.
- The original experiment log: `git show 71f8025^:docs/EXPERIMENT_DESIGN.md`, §8-§10.
- The figures: [`scripts/tools/make_figures.py`](../scripts/tools/make_figures.py).
- Published results: these two commands download them and rebuild the tables in [RESULTS.md](RESULTS.md) with
  both rewards.

  ```bash
  uv run scripts/download.py --groups results
  uv run scripts/report.py --base results/k2_base --model results/k2_step90
  ```

  The Gemma and commercial-model transcripts used in this page are
  not part of the published results.

"""Episode reward for MLE-grep.

Every preset computes the same localization metrics: file, span-hit and line F1, and how many ground-truth
(GT) spans the agent read. Presets differ only in how the episode's `total_reward` is formed.

- `stage3_simple`: answerable tasks score `(F2_file + F1_line + GT_read) / 3`, and 0 unless a submitted line
  overlaps GT. Recall and true positives count only submitted lines that were read on an earlier turn;
  precision denominators count everything submitted. Unanswerable tasks score 1/3 for abstaining
  (`spans=[]`) after a real search.
- `stage3_dense`: `stage3_simple` plus partial credit for reading a GT file or GT span when no submitted
  line hits. This is the reward the Stage 3 model was trained with.
- `teacher`: no read clipping, and `total_reward = span_score`. Used to score frontier-model rollouts that
  label and mine training data, together with the original system-prompt rotation.

Training uses `mle_grep.reward_preset` from the training config (read by `MLEgrepAgentLoop`). veRL's fallback
scorer `integrations/verl_adapter.compute_score`, which runs only when an episode carries no reward, reads
`MLE_GREP_REWARD_PRESET` instead (`RewardConfig.from_env`, default `stage3_dense`).
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from mle_grep_env.tools import ReadSpan
from mle_grep_env.utils import (
    group_read_spans,
    interval_intersection,
    interval_length,
    merge_intervals,
    normalize_rel_path,
)

# span_score = 0.30 * F1_file + 0.35 * F1_span_hit + 0.35 * F1_line
SPAN_SCORE_WEIGHTS = (0.30, 0.35, 0.35)


@dataclass(frozen=True)
class RewardConfig:
    """Reward settings. The defaults are the `stage3_dense` preset, the reward the Stage 3 model was trained with."""

    teacher: bool = False  # total_reward = span_score, no read clipping, original prompt rotation
    require_line_overlap: bool = False  # True: answerable reward is 0 unless a read, submitted line overlaps GT
    gt_read_any_weight: float = 0.5  # blend of "read any GT span" into the GT_read term (partial credit)
    unanswerable_reward: float = 1.0 / 3.0
    min_unans_explore_calls: int = 2  # an abstention earns credit only after this many search/read calls
    block_unread_grep_hit_abstain: bool = True  # no credit for abstaining when grep hit but nothing was read
    max_submit_files: int | None = 6  # submit calls naming more unique files are rejected as malformed

    @property
    def read_clip(self) -> bool:
        return not self.teacher

    @classmethod
    def stage3_dense(cls, **overrides: Any) -> RewardConfig:
        return cls(**overrides)

    @classmethod
    def stage3_simple(cls, **overrides: Any) -> RewardConfig:
        return dataclasses.replace(cls(require_line_overlap=True, gt_read_any_weight=0.0), **overrides)

    @classmethod
    def teacher_mode(cls, **overrides: Any) -> RewardConfig:
        return dataclasses.replace(cls(teacher=True, max_submit_files=None), **overrides)

    @classmethod
    def from_preset(cls, name: str) -> RewardConfig:
        presets = {"stage3_simple": cls.stage3_simple, "stage3_dense": cls.stage3_dense, "teacher": cls.teacher_mode}
        key = name.strip().lower()
        if key not in presets:
            raise ValueError(f"Unknown reward preset {name!r}; expected one of {sorted(presets)}.")
        return presets[key]()

    @classmethod
    def from_env(cls, default: str = "stage3_dense") -> RewardConfig:
        return cls.from_preset(os.environ.get("MLE_GREP_REWARD_PRESET") or default)


REWARD_PRESETS = ("stage3_simple", "stage3_dense", "teacher")


@dataclass
class RewardBreakdown:
    total_reward: float
    span_score: float
    f1_file: float
    file_precision: float
    file_recall: float
    f1_span_hit: float
    span_hit_precision: float
    span_hit_recall: float
    f1_line: float
    line_precision: float
    line_recall: float
    gt_spans_read_ratio: float  # GT spans touched by any read this episode
    gt_spans_read_submitted_ratio: float  # GT spans that were read and also submitted
    malformed_calls: int = 0
    turns_used: int = 1
    duplicate_calls: int = 0
    abstained: bool = False
    did_submit: bool = True
    is_unanswerable: bool = False
    fp_files: int = 0
    unread_submitted_files: int = 0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _group_spans(spans: Sequence[dict[str, Any]]) -> dict[str, list[tuple[int, int]]]:
    by_file: dict[str, list[tuple[int, int]]] = {}
    for sp in spans:
        f = normalize_rel_path(str(sp["file"]))
        s, e = int(sp["start"]), int(sp["end"])
        if f and s >= 1 and e >= s:
            by_file.setdefault(f, []).append((s, e))
    return {f: merge_intervals(ivs) for f, ivs in by_file.items()}


def _fbeta(precision: float, recall: float, beta: float = 1.0) -> float:
    b2 = beta * beta
    denom = b2 * precision + recall
    return ((1.0 + b2) * precision * recall / denom) if denom > 0.0 else 0.0


def _intersect_intervals(a: Sequence[tuple[int, int]], b: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Closed-interval intersection of two sorted, merged interval lists."""
    out: list[tuple[int, int]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo <= hi:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def stage3_total(
    cfg: RewardConfig,
    *,
    is_unanswerable: bool,
    did_submit: bool,
    abstained: bool,
    file_precision: float,
    file_recall: float,
    line_precision: float,
    line_recall: float,
    gt_read_submitted: float,
    gt_read_any: float,
    explore_calls: int,
    read_calls: int,
    grep_returned_hits: bool,
) -> float:
    """Stage 3 total reward from episode metrics; shared by the env and offline replay of eval records."""
    if not did_submit:
        return 0.0
    if is_unanswerable:
        # explore_calls already includes reads; never add them.
        searched = max(explore_calls, read_calls) >= max(1, cfg.min_unans_explore_calls)
        blind_quit = cfg.block_unread_grep_hit_abstain and grep_returned_hits and read_calls == 0
        return cfg.unanswerable_reward if (abstained and searched and not blind_quit) else 0.0
    if abstained:
        return 0.0
    w_any = max(0.0, min(1.0, cfg.gt_read_any_weight))
    gt_read = (1.0 - w_any) * gt_read_submitted + w_any * gt_read_any
    if cfg.require_line_overlap and (file_recall <= 0.0 or line_recall <= 0.0):
        return 0.0
    if file_recall <= 0.0 and (w_any <= 0.0 or gt_read <= 0.0):
        return 0.0
    return (_fbeta(file_precision, file_recall, 2.0) + _fbeta(line_precision, line_recall) + gt_read) / 3.0


def compute_reward(
    predicted_spans: Sequence[dict[str, Any]],
    gt_files: Sequence[str],
    gt_spans: Sequence[dict[str, Any]],
    neutral_files: Sequence[str] = (),
    read_spans: Iterable[ReadSpan] = (),
    turns_used: int = 1,
    duplicate_calls: int = 0,
    malformed_calls: int = 0,
    cfg: RewardConfig = RewardConfig(),
    *,
    did_submit: bool = True,
    explore_calls: int = 0,
    read_calls: int | None = None,
    grep_returned_hits: bool = False,
) -> RewardBreakdown:
    """Score one episode's submission against its ground truth.

    `read_spans` are the line ranges the agent read before submitting. `neutral_files` are relevant but
    optional files: submitting them is neither credited nor counted against precision.
    """
    gt_file_set = {normalize_rel_path(f) for f in gt_files if f}
    neutral_only = {normalize_rel_path(f) for f in neutral_files if f} - gt_file_set
    is_unanswerable = not gt_file_set

    pred_by_file = _group_spans(predicted_spans)
    gt_by_file = _group_spans(gt_spans)
    pred_file_set = set(pred_by_file)
    abstained = did_submit and not pred_file_set

    read_spans_list = list(read_spans)
    read_by_file = group_read_spans(read_spans_list)
    n_read_calls = read_calls if read_calls is not None else len(read_spans_list)

    # Credited submission: with read clipping, only submitted lines that were also read.
    if cfg.read_clip:
        credit_by_file = {
            f: inter for f, ivs in pred_by_file.items() if f in read_by_file and (inter := _intersect_intervals(ivs, read_by_file[f]))
        }
    else:
        credit_by_file = pred_by_file

    # 1. File F1: true positives on credited files, precision over all submitted non-neutral files.
    tp_files = len(set(credit_by_file) & gt_file_set)
    effective_pred_files = len(pred_file_set - neutral_only)
    file_recall = (tp_files / len(gt_file_set)) if gt_file_set else 0.0
    file_precision = (tp_files / effective_pred_files) if effective_pred_files > 0 else 0.0
    f1_file = _fbeta(file_precision, file_recall)

    # 2. Span-hit F1: a GT span is hit if credited lines overlap it; a submitted span is a true positive if
    # it is surgical (mostly GT) or a reasonably tight enclosure of a GT span.
    hit_gt = sum(
        1
        for sp in gt_spans
        if (sf := normalize_rel_path(str(sp["file"]))) in credit_by_file
        and interval_intersection([(int(sp["start"]), int(sp["end"]))], credit_by_file[sf]) > 0
    )
    span_hit_recall = (hit_gt / len(gt_spans)) if gt_spans else 0.0

    tp_pred_spans = effective_pred_spans = 0
    for f, pred_ivs in pred_by_file.items():
        if f in neutral_only:
            continue
        gt_ivs = gt_by_file.get(f, [])
        read_ivs = read_by_file.get(f, []) if cfg.read_clip else None
        for ps, pe in pred_ivs:
            effective_pred_spans += 1
            if not gt_ivs:
                continue
            plen = pe - ps + 1
            scored_ivs = _intersect_intervals([(ps, pe)], read_ivs) if read_ivs is not None else [(ps, pe)]
            if not scored_ivs:
                continue
            ov = interval_intersection(scored_ivs, gt_ivs)
            if ov <= 0:
                continue
            is_surgical = (ov / plen >= 0.5) or (ov >= 3 and ov / plen >= 0.25)
            is_enclosure = not is_surgical and any(
                (ov_i := interval_intersection(scored_ivs, [(gs, ge)])) > 0
                and (ov_i / (ge - gs + 1) >= 0.5)
                and plen <= max(120, 3 * (ge - gs + 1))
                for gs, ge in gt_ivs
            )
            if is_surgical or is_enclosure:
                tp_pred_spans += 1
    span_hit_precision = (tp_pred_spans / effective_pred_spans) if effective_pred_spans > 0 else 0.0
    f1_span_hit = _fbeta(span_hit_precision, span_hit_recall)

    # 3. Line F1: credited ∩ GT lines over all GT lines / all submitted non-neutral lines.
    inter_lines = sum(
        interval_intersection(gt_ivs, credit_by_file[f]) for f, gt_ivs in gt_by_file.items() if f in credit_by_file
    )
    total_gt_lines = sum(interval_length(ivs) for ivs in gt_by_file.values())
    effective_pred_lines = sum(interval_length(ivs) for f, ivs in pred_by_file.items() if f not in neutral_only)
    line_recall = (inter_lines / total_gt_lines) if total_gt_lines > 0 else 0.0
    line_precision = (inter_lines / effective_pred_lines) if effective_pred_lines > 0 else 0.0
    f1_line = _fbeta(line_precision, line_recall)

    w_file, w_span, w_line = SPAN_SCORE_WEIGHTS
    span_score = w_file * f1_file + w_span * f1_span_hit + w_line * f1_line

    # 4. GT read coverage: any read this episode, and read and also submitted.
    touched = touched_submitted = 0
    for sp in gt_spans:
        sf = normalize_rel_path(str(sp["file"]))
        gt_iv = [(int(sp["start"]), int(sp["end"]))]
        if sf in read_by_file and interval_intersection(gt_iv, read_by_file[sf]) > 0:
            touched += 1
            if sf in credit_by_file and interval_intersection(gt_iv, credit_by_file[sf]) > 0:
                touched_submitted += 1
    gt_read_ratio = (touched / len(gt_spans)) if gt_spans else 0.0
    gt_read_submitted_ratio = (touched_submitted / len(gt_spans)) if gt_spans else 0.0

    if cfg.teacher:
        total = span_score
    else:
        total = stage3_total(
            cfg,
            is_unanswerable=is_unanswerable,
            did_submit=did_submit,
            abstained=abstained,
            file_precision=file_precision,
            file_recall=file_recall,
            line_precision=line_precision,
            line_recall=line_recall,
            gt_read_submitted=gt_read_submitted_ratio,
            gt_read_any=gt_read_ratio,
            explore_calls=int(explore_calls),
            read_calls=int(n_read_calls),
            grep_returned_hits=grep_returned_hits,
        )

    return RewardBreakdown(
        total_reward=total,
        span_score=span_score,
        f1_file=f1_file,
        file_precision=file_precision,
        file_recall=file_recall,
        f1_span_hit=f1_span_hit,
        span_hit_precision=span_hit_precision,
        span_hit_recall=span_hit_recall,
        f1_line=f1_line,
        line_precision=line_precision,
        line_recall=line_recall,
        gt_spans_read_ratio=gt_read_ratio,
        gt_spans_read_submitted_ratio=gt_read_submitted_ratio,
        malformed_calls=malformed_calls,
        turns_used=turns_used,
        duplicate_calls=duplicate_calls,
        abstained=abstained,
        did_submit=did_submit,
        is_unanswerable=is_unanswerable,
        fp_files=len(pred_file_set - gt_file_set - neutral_only),
        unread_submitted_files=len(pred_file_set - set(read_by_file)),
    )

"""Re-score saved eval records under a Stage 3 reward preset without re-running the episodes.

Eval records (`python -m mle_grep_env.cli eval` JSONL) store each episode's metrics. `stage3_total` turns those metrics into the
Stage 3 reward exactly as the env does online, so records from runs scored with another preset (for example
teacher rollouts) can be compared on the same reward.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mle_grep_env.reward import RewardConfig, stage3_total
from mle_grep_env.utils import load_jsonl


@dataclass(frozen=True)
class EpisodeRecord:
    task_id: str
    is_unanswerable: bool
    did_submit: bool
    abstained: bool
    file_precision: float
    file_recall: float
    line_precision: float
    line_recall: float
    gt_read_any: float
    gt_read_submitted: float
    explore_calls: int
    read_calls: int
    grep_returned_hits: bool


def parse_episode_record(row: Mapping[str, Any], *, is_unanswerable: bool = False) -> EpisodeRecord:
    """Read the metrics of one eval record (`{"reward": {...}, "info": {...}, "submitted_spans": [...]}`)."""
    rew = row.get("reward") if isinstance(row.get("reward"), Mapping) else {}
    info = row.get("info") if isinstance(row.get("info"), Mapping) else {}
    pred_files = {s["file"] for s in (row.get("submitted_spans") or []) if isinstance(s, Mapping) and s.get("file")}
    gt_files = [f for f in (row.get("gt_files") or []) if f]

    did_submit = bool(rew.get("did_submit", info.get("reason") != "max_turns" or bool(pred_files)))
    gt_read_any = float(rew.get("gt_spans_read_ratio", 0.0))
    return EpisodeRecord(
        task_id=str(row.get("task_id", "")),
        is_unanswerable=is_unanswerable or not gt_files,
        did_submit=did_submit,
        abstained=bool(rew.get("abstained", did_submit and not pred_files)),
        file_precision=float(rew.get("file_precision", 0.0)),
        file_recall=float(rew.get("file_recall", 0.0)),
        line_precision=float(rew.get("line_precision", 0.0)),
        line_recall=float(rew.get("line_recall", 0.0)),
        gt_read_any=gt_read_any,
        # Records written before this field existed fall back to the episode-wide ratio.
        gt_read_submitted=float(rew.get("gt_spans_read_submitted_ratio", gt_read_any)),
        explore_calls=int(info.get("effective_explore_calls", info.get("explore_calls", 0))),
        read_calls=int(info.get("effective_read_calls", info.get("read_calls", 0))),
        grep_returned_hits=bool(info.get("effective_grep_returned_hits", info.get("grep_returned_hits", False))),
    )


def score_episode(ep: EpisodeRecord, cfg: RewardConfig) -> float:
    if cfg.teacher:
        raise ValueError("Replay re-scores the Stage 3 total; the teacher preset's total is the stored span_score.")
    return stage3_total(
        cfg,
        is_unanswerable=ep.is_unanswerable,
        did_submit=ep.did_submit,
        abstained=ep.abstained,
        file_precision=ep.file_precision,
        file_recall=ep.file_recall,
        line_precision=ep.line_precision,
        line_recall=ep.line_recall,
        gt_read_submitted=ep.gt_read_submitted,
        gt_read_any=ep.gt_read_any,
        explore_calls=ep.explore_calls,
        read_calls=ep.read_calls,
        grep_returned_hits=ep.grep_returned_hits,
    )


def replay_eval_file(path: Path, cfg: RewardConfig, *, is_unanswerable: bool = False) -> list[float]:
    """Re-score every record of an eval `.jsonl` file (or `.json` report with a `results` list)."""
    if path.suffix.lower() == ".jsonl":
        rows = load_jsonl(path)
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data["results"] if isinstance(data, dict) else data
    return [score_episode(parse_episode_record(r, is_unanswerable=is_unanswerable), cfg) for r in rows]

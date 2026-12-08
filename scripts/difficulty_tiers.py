#!/usr/bin/env python3
"""Give each training task a difficulty tier from a reference model's score.

The reference model's submitted spans (rollouts.py reference) are scored against the denoised ground truth (denoise.py) with
the localization span score. Tasks the reference model localizes well are easy; the thresholds and the score field
name come from the `tiers` block of the curriculum in the training config:

    span_score <  hard_below          -> gold_hard
    span_score <  easy_at_or_above    -> medium
    otherwise                         -> easy

Tasks dropped by the denoise audit, or missing from the denoised parquet, get no tier. build_rl_dataset.py keeps only tiered
tasks and maps gold_hard to the curriculum's `hard` tier.

    python scripts/difficulty_tiers.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing
from mle_grep_env.reward import RewardConfig, compute_reward
from mle_grep_env.utils import iter_jsonl

TRAIN_CONFIG = Path("configs/train/k2_horizon_3p7b_lora64.yaml")


def load_tier_spec(config_path: Path) -> dict:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return cfg["trainer"]["v1"]["sampler"]["sampler_kwargs"]["curriculum"]["tiers"]


def tier_for(score: float, spec: dict) -> str:
    if score < float(spec["hard_below"]):
        return "gold_hard"
    return "medium" if score < float(spec["easy_at_or_above"]) else "easy"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--reference-rollouts", type=Path, default=Path("data/rollouts/reference_train.jsonl"))
    p.add_argument("--denoised-parquet", type=Path, default=Path("data/denoised/train.parquet"))
    p.add_argument("--drop-ids-json", type=Path, default=Path("data/denoised/drop_ids.json"))
    p.add_argument("--train-config", type=Path, default=TRAIN_CONFIG, help="Reads the curriculum `tiers` block")
    p.add_argument("--out-jsonl", type=Path, default=Path("data/tiers.jsonl"))
    args = p.parse_args()

    spec = load_tier_spec(args.train_config)
    score_field = str(spec["score_field"])
    tasks = {str(r["task_id"]): r for r in pq.read_table(args.denoised_parquet).to_pylist()}
    drops = set(json.loads(args.drop_ids_json.read_text(encoding="utf-8")))
    metrics = RewardConfig.teacher_mode()  # span_score = 0.30 F1_file + 0.35 F1_span_hit + 0.35 F1_line

    rows, seen = [], set()
    for rec in iter_jsonl(args.reference_rollouts):
        tid = str(rec["task_id"])
        if tid in seen or tid in drops or tid not in tasks:
            continue
        seen.add(tid)
        gt = tasks[tid]
        bd = compute_reward(rec.get("submitted_spans") or [], gt["gt_files"], gt["gt_spans"], gt["neutral_files"], cfg=metrics)
        score = float(bd.span_score)
        rows.append(
            {
                "task_id": tid,
                "language": gt.get("language"),
                score_field: round(score, 4),
                "f1_file": round(float(bd.f1_file), 4),
                "f1_line": round(float(bd.f1_line), 4),
                "tier": tier_for(score, spec),
            }
        )

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "out": str(args.out_jsonl),
                "tiered": len(rows),
                "tiers": dict(Counter(r["tier"] for r in rows)),
                f"mean_{score_field}": round(sum(r[score_field] for r in rows) / max(1, len(rows)), 4),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

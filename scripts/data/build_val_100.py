#!/usr/bin/env python3
"""Pick the 100-task validation subset used during RL training (`data/eval/val_100.parquet`).

Stratified by number of ground-truth files (1: 45, 2: 25, 3: 15, 4+: 15) from the dataset's validation split,
greedily balancing repos and the query style the teacher saw (from its validation rollouts).

    python scripts/data/build_val_100.py
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # run without installing
from mle_grep_env.utils import iter_jsonl

TARGETS = {"1f": 45, "2f": 25, "3f": 15, "4+f": 15}


def gt_bin(n_files: int) -> str:
    return {1: "1f", 2: "2f", 3: "3f"}.get(n_files, "4+f")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--validation-parquet", type=Path, default=Path("data/dataset/validation.parquet"))
    p.add_argument("--teacher-rollouts", type=Path, default=Path("data/rollouts/teacher_validation.jsonl"))
    p.add_argument("--out", type=Path, default=Path("data/eval/val_100.parquet"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    table = pq.read_table(args.validation_parquet)
    rows = table.to_pylist()
    query_col = {str(r["task_id"]): r.get("query_source_col") for r in iter_jsonl(args.teacher_rollouts)}

    bins: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for idx, r in enumerate(rows):
        bins[gt_bin(len(r.get("gt_files") or []))].append((idx, r))

    rng = random.Random(args.seed)
    picked: list[int] = []
    repo_used: Counter[str] = Counter()
    style_used: Counter[str] = Counter()
    for b, k in TARGETS.items():
        pool = list(bins[b])
        rng.shuffle(pool)
        for _ in range(k):
            pool.sort(key=lambda it: (repo_used[it[1]["repo"]], style_used[query_col.get(str(it[1]["task_id"]), "?")]))
            idx, r = pool.pop(0)
            picked.append(idx)
            repo_used[r["repo"]] += 1
            style_used[query_col.get(str(r["task_id"]), "?")] += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.take(pa.array(sorted(picked))), args.out)
    print(f"Wrote {args.out}: {len(picked)} tasks across {len(repo_used)} repos; styles {dict(style_used)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Roll out an OpenAI-compatible model on the training tasks.

Two runs feed the later scripts:

    teacher    every training task, harnesses rotated, no hints. denoise.py audits the labels against these
               rollouts, and build_rl_dataset.py keeps only tasks the teacher found (f1_file > 0).
               The reported run used gpt-6.2-sol (7,209 of the 14,990 tasks were rolled out).
    reference  the tasks the teacher solved on the denoised labels (span score >= --min-teacher-span), with the
               teacher's query, pi harness and temperature 0. difficulty_tiers.py tiers tasks by these scores.
               The reported run used gpt-6-luna.

    OPENAI_BASE_URL=... OPENAI_API_KEY=... python scripts/rollouts.py teacher --model gpt-6.2-sol
    OPENAI_BASE_URL=... OPENAI_API_KEY=... python scripts/rollouts.py reference --model gpt-6-luna

Rollouts are appended to the output file as they finish; rerunning skips task ids already in it.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing
from mle_grep_env.checkout_pool import CheckoutPool
from mle_grep_env.dataloader import DataLoaderConfig, MLEgrepDataset, TrainingSample
from mle_grep_env.env import MLEgrepEnv, run_openai_rollout
from mle_grep_env.llm import make_client
from mle_grep_env.reward import RewardConfig, compute_reward
from mle_grep_env.tool_schemas import PROFILES
from mle_grep_env.utils import iter_jsonl, pr_sort_key

logger = logging.getLogger("rollouts")
METRICS = RewardConfig.teacher_mode()  # original prompt rotation; reward = localization span score


def teacher_samples(args: argparse.Namespace, done: set[str]) -> list[TrainingSample]:
    profiles = list(PROFILES)
    cfg = DataLoaderConfig(
        profiles=tuple(profiles), vary_budgets=False, dir_hint_ratio=0.0, neutral_anchor_ratio=0.0, raw_traceback_ratio=0.0
    )
    ds = MLEgrepDataset(args.tasks, cfg)
    samples: list[TrainingSample] = []
    for idx, row in enumerate(ds.rows):
        if str(row["task_id"]) in done:
            continue
        samples.append(ds.get_sample(idx, epoch=0, profile_override=profiles[len(samples) % len(profiles)]))
    return samples


def reference_samples(args: argparse.Namespace, done: set[str]) -> list[TrainingSample]:
    tasks = {str(r["task_id"]): r for r in pq.read_table(args.tasks).to_pylist()}
    drops = set(json.loads(args.drop_ids_json.read_text(encoding="utf-8")))
    samples: list[TrainingSample] = []
    seen: set[str] = set()
    for rec in iter_jsonl(args.teacher_rollouts):
        tid = str(rec["task_id"])
        row = tasks.get(tid)
        if row is None or tid in drops or tid in done or tid in seen:
            continue
        seen.add(tid)
        teacher = compute_reward(
            rec.get("submitted_spans") or [], row["gt_files"], row["gt_spans"], row["neutral_files"], cfg=METRICS
        )
        if teacher.span_score < args.min_teacher_span:
            continue
        q_col = str(rec.get("query_source_col") or "query")
        samples.append(
            TrainingSample(
                task_id=tid,
                repo=str(row["repo"]),
                base_commit=str(row["base_commit"]),
                language=str(row.get("language") or "python"),
                query_type=str(row.get("query_type") or "real_pr"),
                changed_lines=int(row.get("changed_lines") or 0),
                prompt=str(row.get(q_col) or row.get("query") or "").strip(),
                query_source_col=q_col,
                hint_type="none",
                harness_profile="pi",
                gt_files=list(row["gt_files"]),
                gt_spans=list(row["gt_spans"]),
                neutral_files=list(row["neutral_files"]),
                max_turns=args.max_turns,
                max_parallel_calls=args.max_parallel_calls,
                max_total_calls=None,
            )
        )
    return samples


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("mode", choices=["teacher", "reference"])
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default=None, help="Default: $OPENAI_BASE_URL")
    p.add_argument("--api-key", default=None, help="Default: $OPENAI_API_KEY")
    p.add_argument("--tasks", type=Path, default=None, help="Default: data/dataset/train.parquet (teacher), data/denoised/train.parquet (reference)")
    p.add_argument("--out-jsonl", type=Path, default=None, help="Default: data/rollouts/<mode>_train.jsonl")
    p.add_argument("--teacher-rollouts", type=Path, default=Path("data/rollouts/teacher_train.jsonl"))
    p.add_argument("--drop-ids-json", type=Path, default=Path("data/denoised/drop_ids.json"))
    p.add_argument("--min-teacher-span", type=float, default=0.45)
    p.add_argument("--temperature", type=float, default=None, help="Default: 0.2 (teacher), 0.0 (reference)")
    p.add_argument("--max-turns", type=int, default=5)
    p.add_argument("--max-parallel-calls", type=int, default=8)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="0 = all pending tasks")
    p.add_argument("--repos-dir", type=Path, default=Path("data/repos"))
    p.add_argument("--pool-dir", type=Path, default=None, help="Checkout pool directory (default: a temporary one)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    teacher = args.mode == "teacher"
    args.tasks = args.tasks or Path("data/dataset/train.parquet" if teacher else "data/denoised/train.parquet")
    args.out_jsonl = args.out_jsonl or Path(f"data/rollouts/{args.mode}_train.jsonl")
    temperature = args.temperature if args.temperature is not None else (0.2 if teacher else 0.0)

    done = {str(r["task_id"]) for r in iter_jsonl(args.out_jsonl, skip_invalid=True)}
    samples = (teacher_samples if teacher else reference_samples)(args, done)
    samples.sort(key=lambda s: pr_sort_key(s.task_id, s.repo, s.base_commit))  # fast incremental checkouts
    if args.limit > 0:
        samples = samples[: args.limit]
    logger.info("%s rollouts with %s: %d done, %d pending", args.mode, args.model, len(done), len(samples))
    if not samples:
        return

    client = make_client(args.base_url, args.api_key, timeout=180.0)
    pool = CheckoutPool(repos_dir=args.repos_dir, mount_dir=args.pool_dir, max_entries=max(24, args.concurrency + 8))
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    started, n_ok, n_err, span_sum = time.monotonic(), 0, 0, 0.0

    def run_one(sample: TrainingSample) -> dict:
        env = MLEgrepEnv(pool=pool, max_turns=args.max_turns, max_parallel_calls=args.max_parallel_calls, reward_cfg=METRICS)
        return run_openai_rollout(
            env=env, sample=sample, client=client, model=args.model, temperature=temperature, include_transcript=teacher
        )

    try:
        with args.out_jsonl.open("a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=args.concurrency) as tp:
            futs = {tp.submit(run_one, s): s for s in samples}
            for fut in as_completed(futs):
                try:
                    res = fut.result()
                except Exception as exc:  # keep going; a rerun retries failed tasks
                    n_err += 1
                    logger.warning("failed %s: %s", futs[fut].task_id, exc)
                    continue
                with lock:
                    out.write(json.dumps(res, ensure_ascii=False) + "\n")
                    out.flush()
                n_ok += 1
                span_sum += float(res["reward"]["span_score"])
                if n_ok % 25 == 0 or n_ok + n_err == len(samples):
                    rate = n_ok / max(1e-3, time.monotonic() - started)
                    logger.info(
                        "%d/%d done, %d failed | mean span %.4f | %.2f ep/s", n_ok, len(samples), n_err, span_sum / n_ok, rate
                    )
    finally:
        client.close()
        pool.clear()


if __name__ == "__main__":
    main()

"""CLI helper for inspecting MLE-grep RL DataLoader batches and running concurrent evaluations."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from mle_grep_env.checkout_pool import CheckoutPool
from mle_grep_env.dataloader import DataLoaderConfig, GroupedBatchSampler, MLEgrepDataset, TrainingSample
from mle_grep_env.env import MLEgrepEnv, run_openai_rollout
from mle_grep_env.llm import make_client
from mle_grep_env.reward import REWARD_PRESETS, RewardConfig
from mle_grep_env.tool_schemas import PROFILES
from mle_grep_env.utils import (
    aggregate_episode_metrics,
    configure_logging,
    iter_jsonl,
    pr_sort_key,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mle_grep_env.cli",
        description="Inspect MLE-grep RL batches and run multi-turn code-localization evaluations across harness profiles.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_batch = sub.add_parser("sample-batch", help="Preview a grouped RL batch with style rotation, hints, and harness profiles")
    p_batch.add_argument("--data", type=Path, default=Path("data/dataset/train.parquet"))
    p_batch.add_argument("--batch-size", type=int, default=8)
    p_batch.add_argument("--epoch", type=int, default=0)

    p_eval = sub.add_parser("eval", help="Run concurrent multi-turn tool-calling evaluation via OpenAI-compatible endpoint")
    p_eval.add_argument("--data", type=Path, default=Path("data/dataset/test.parquet"))
    p_eval.add_argument("--repos-dir", type=Path, default=Path("data/repos"))
    p_eval.add_argument("--pool-dir", type=Path, default=None, help="Optional checkout pool directory")
    p_eval.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint (default: $OPENAI_BASE_URL)")
    p_eval.add_argument("--model", required=True)
    p_eval.add_argument("--api-key", default=None, help="Default: $OPENAI_API_KEY")
    p_eval.add_argument("--profiles", nargs="+", default=list(PROFILES.keys()), choices=list(PROFILES.keys()))
    p_eval.add_argument("--limit", type=int, default=70, help="Number of tasks to evaluate (0 = all rows in dataset)")
    p_eval.add_argument("--concurrency", type=int, default=8, help="Concurrent evaluation episodes (default: 8)")
    p_eval.add_argument("--max-turns", type=int, default=5)
    p_eval.add_argument("--max-parallel-calls", type=int, default=8)
    p_eval.add_argument("--max-total-calls", type=int, default=None)
    p_eval.add_argument("--max-output-lines", type=int, default=25)
    p_eval.add_argument("--max-output-chars", type=int, default=1800)
    p_eval.add_argument("--max-read-lines", type=int, default=65)
    p_eval.add_argument("--max-read-chars", type=int, default=2800)
    p_eval.add_argument("--vary-budgets", action="store_true")
    p_eval.add_argument("--temperature", type=float, default=0.2)
    p_eval.add_argument("--top-p", type=float, default=None)
    p_eval.add_argument("--max-tokens", type=int, default=None)
    p_eval.add_argument("--chat-template-kwargs", default=None)
    p_eval.add_argument(
        "--reward-preset",
        default="stage3_dense",
        choices=REWARD_PRESETS,
        help="stage3_dense: the training reward; teacher: total = span_score with the original prompt rotation",
    )
    p_eval.add_argument("--no-hints", action="store_true")
    p_eval.add_argument("--paired", action="store_true")
    p_eval.add_argument("--save-transcripts", action="store_true")
    p_eval.add_argument("--checkpoint", type=Path, default=None)
    p_eval.add_argument("--output", type=Path, default=None)

    p_verl = sub.add_parser("export-verl", help="Export train/validation Parquet splits for veRL multi-turn GRPO")
    p_verl.add_argument("--train", type=Path, default=Path("data/dataset/train.parquet"))
    p_verl.add_argument("--val", type=Path, default=Path("data/dataset/validation.parquet"))
    p_verl.add_argument("--out-dir", type=Path, default=Path("data/verl"))
    p_verl.add_argument("--profiles", nargs="+", default=["pi"], choices=list(PROFILES.keys()))
    p_verl.add_argument("--epoch", type=int, default=0)
    p_verl.add_argument("--limit", type=int, default=0, help="0 = full split")
    p_verl.add_argument("--fixed-budgets", action="store_true")

    return parser


def _select_stratified_samples(
    ds: MLEgrepDataset,
    limit: int,
    profiles: list[str],
    paired: bool = False,
) -> list[TrainingSample]:
    """Spread samples evenly across all repos in the split and rotate (or pair) across harness profiles."""
    by_repo: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(ds.rows):
        by_repo[row["repo"]].append(idx)

    repo_names = sorted(by_repo)
    total_target = len(ds) if limit <= 0 else min(limit, len(ds))
    if total_target >= len(ds):
        selected_indices = list(range(len(ds)))
    else:
        selected_indices: list[int] = []
        selected_set: set[int] = set()
        cursors = {r: 0 for r in repo_names}
        while len(selected_indices) < total_target:
            progressed = False
            for r in repo_names:
                if len(selected_indices) >= total_target:
                    break
                c = cursors[r]
                repo_idxs = by_repo[r]
                if c < len(repo_idxs):
                    stride = max(1, len(repo_idxs) // max(1, (total_target // len(repo_names)) + 1))
                    pos = (c * stride) % len(repo_idxs)
                    while repo_idxs[pos] in selected_set:
                        pos = (pos + 1) % len(repo_idxs)
                    pick = repo_idxs[pos]
                    selected_indices.append(pick)
                    selected_set.add(pick)
                    cursors[r] = c + 1
                    progressed = True
            if not progressed:
                break

    if paired:
        return [ds.get_sample(idx, epoch=0, profile_override=p) for idx in selected_indices for p in profiles]
    return [ds.get_sample(idx, epoch=0, profile_override=profiles[i % len(profiles)]) for i, idx in enumerate(selected_indices)]


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    logger = logging.getLogger(__name__)
    args = build_parser().parse_args(argv)

    if args.command == "sample-batch":
        ds = MLEgrepDataset(args.data, DataLoaderConfig())
        first_batch = next(GroupedBatchSampler(ds, batch_size=args.batch_size).iter_batches(epoch=args.epoch))
        preview = [
            {
                "task_id": s.task_id,
                "repo": s.repo,
                "base_commit": s.base_commit[:10],
                "harness_profile": s.harness_profile,
                "max_turns": s.max_turns,
                "max_parallel_calls": s.max_parallel_calls,
                "max_total_calls": s.max_total_calls,
                "query_source_col": s.query_source_col,
                "hint_type": s.hint_type,
                "prompt_preview": s.prompt[:160],
            }
            for s in first_batch
        ]
        print(json.dumps(preview, indent=2))
        return 0

    if args.command == "export-verl":
        from mle_grep_env.integrations.verl_adapter import prepare_verl_parquet

        train_cfg = DataLoaderConfig(profiles=tuple(args.profiles), vary_budgets=not args.fixed_budgets)
        val_cfg = DataLoaderConfig(
            profiles=tuple(args.profiles), vary_budgets=False, dir_hint_ratio=0.0, neutral_anchor_ratio=0.0, raw_traceback_ratio=0.0
        )
        lim = args.limit if args.limit > 0 else None
        n_train = prepare_verl_parquet(args.train, args.out_dir / "train.parquet", epoch=args.epoch, cfg=train_cfg, limit=lim)
        n_val = (
            prepare_verl_parquet(args.val, args.out_dir / "validation.parquet", epoch=0, cfg=val_cfg, limit=lim)
            if args.val and args.val.exists()
            else 0
        )
        print(
            json.dumps(
                {
                    "train_parquet": str(args.out_dir / "train.parquet"),
                    "train_rows": n_train,
                    "val_parquet": str(args.out_dir / "validation.parquet") if n_val else None,
                    "val_rows": n_val,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "eval":
        dl_cfg = DataLoaderConfig(
            profiles=tuple(args.profiles),
            vary_budgets=args.vary_budgets,
            dir_hint_ratio=0.0 if args.no_hints else 0.10,
            neutral_anchor_ratio=0.0 if args.no_hints else 0.10,
            raw_traceback_ratio=0.0 if args.no_hints else 0.10,
        )
        ds = MLEgrepDataset(args.data, dl_cfg)
        samples = _select_stratified_samples(ds, limit=args.limit, profiles=list(args.profiles), paired=args.paired)
        samples.sort(key=lambda s: pr_sort_key(s.task_id, s.repo, s.base_commit))

        results: list[dict[str, Any]] = []
        completed_keys: set[tuple[str, str]] = set()
        if args.checkpoint is not None:
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            for rec in iter_jsonl(args.checkpoint, skip_invalid=True):
                key = (rec["task_id"], rec["harness_profile"])
                if key not in completed_keys:
                    completed_keys.add(key)
                    results.append(rec)
            if results:
                logger.info("Resumed %d completed episodes from checkpoint %s", len(results), args.checkpoint)

        pending = [s for s in samples if (s.task_id, s.harness_profile) not in completed_keys]
        pool = CheckoutPool(repos_dir=args.repos_dir, mount_dir=args.pool_dir, max_entries=max(32, args.concurrency + 8))
        errors: list[str] = []
        started = time.monotonic()
        workers = max(1, min(args.concurrency, max(1, len(pending))))
        client = make_client(args.base_url, args.api_key, timeout=180.0)
        ckpt_lock = threading.Lock()
        ckpt_fh = args.checkpoint.open("a", encoding="utf-8") if args.checkpoint is not None else None
        chat_tpl_kwargs = json.loads(args.chat_template_kwargs) if args.chat_template_kwargs else None
        reward_cfg = RewardConfig.from_preset(args.reward_preset)
        logger.info("Eval reward preset %s: %s", args.reward_preset, reward_cfg)

        def _eval_one(sample: TrainingSample) -> dict[str, Any]:
            env = MLEgrepEnv(
                pool=pool,
                max_turns=args.max_turns,
                max_parallel_calls=args.max_parallel_calls,
                max_total_calls=args.max_total_calls,
                max_output_lines=args.max_output_lines,
                max_output_chars=args.max_output_chars,
                max_read_lines=args.max_read_lines,
                max_read_chars=args.max_read_chars,
                reward_cfg=reward_cfg,
            )
            return run_openai_rollout(
                env=env,
                sample=sample,
                client=client,
                model=args.model,
                temperature=args.temperature,
                top_p=args.top_p,
                include_transcript=args.save_transcripts,
                max_tokens=args.max_tokens,
                chat_template_kwargs=chat_tpl_kwargs,
            )

        logger.info(
            "Starting eval of %s on %d episodes (%d pending, %d resumed; %d profiles, concurrency=%d, no_hints=%s)",
            args.model, len(samples), len(pending), len(results), len(args.profiles), args.concurrency, args.no_hints,
        )
        progress_every = 50 if len(samples) >= 500 else 10
        try:
            if pending:
                with ThreadPoolExecutor(max_workers=workers) as tp:
                    futs = {tp.submit(_eval_one, s): s for s in pending}
                    for done_new, fut in enumerate(as_completed(futs), start=1):
                        sample = futs[fut]
                        try:
                            res = fut.result()
                            results.append(res)
                            if ckpt_fh is not None:
                                with ckpt_lock:
                                    ckpt_fh.write(json.dumps(res) + "\n")
                                    ckpt_fh.flush()
                            if done_new % progress_every == 0 or done_new == len(pending):
                                total_done = len(results)
                                cur_avg = sum(r["reward"]["total_reward"] for r in results) / total_done
                                cur_f1 = sum(r["reward"]["f1_file"] for r in results) / total_done
                                rate = done_new / max(1e-3, time.monotonic() - started)
                                eta_min = (len(pending) - done_new) / max(1e-3, rate) / 60.0
                                logger.info(
                                    "Eval progress: %d/%d done | avg_reward=%.3f avg_f1_file=%.3f | %.2f ep/s | ETA %.1fm | shm_hits=%d incr=%d cold=%d",
                                    total_done, len(samples), cur_avg, cur_f1, rate, eta_min,
                                    pool.hits, pool.incremental_switches, pool.misses - pool.incremental_switches,
                                )
                        except Exception as exc:
                            err_msg = f"{sample.task_id} ({sample.harness_profile}): {exc}"
                            errors.append(err_msg)
                            logger.error("Eval episode failed: %s", err_msg)
        finally:
            if ckpt_fh is not None:
                ckpt_fh.close()
            client.close()
            pool.clear()

        by_profile: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_style: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in results:
            by_profile[r["harness_profile"]].append(r)
            by_repo[r["repo"]].append(r)
            by_lang[r["language"]].append(r)
            by_style[r["query_source_col"]].append(r)

        n_res = max(1, len(results))
        avg_checkout_ms = sum(r["info"].get("checkout_ms", 0.0) for r in results) / n_res
        avg_tool_ms = sum(r["info"].get("tool_ms", 0.0) for r in results) / n_res
        avg_llm_ms = sum(r["info"].get("llm_ms", 0.0) for r in results) / n_res
        perf = {
            "avg_checkout_ms": round(avg_checkout_ms, 2),
            "avg_tool_ms": round(avg_tool_ms, 2),
            "avg_llm_ms": round(avg_llm_ms, 2),
            "harness_overhead_pct": round(100.0 * (avg_checkout_ms + avg_tool_ms) / max(1e-6, avg_checkout_ms + avg_tool_ms + avg_llm_ms), 2),
            "total_nudges": sum(r["info"].get("nudges_count", 0) for r in results),
            "shm_hits": pool.hits,
            "shm_incremental_switches": pool.incremental_switches,
            "shm_cold_extracts": pool.misses - pool.incremental_switches,
            "shm_misses": pool.misses,
        }
        summary = {
            "model": args.model,
            "data": str(args.data),
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "episodes_requested": len(samples),
            "episodes_completed": len(results),
            "errors_count": len(errors),
            "perf": perf,
            "overall": aggregate_episode_metrics(results),
            "by_harness": {k: aggregate_episode_metrics(v) for k, v in sorted(by_profile.items())},
            "by_repo": {k: aggregate_episode_metrics(v) for k, v in sorted(by_repo.items())},
            "by_language": {k: aggregate_episode_metrics(v) for k, v in sorted(by_lang.items())},
            "by_query_style": {k: aggregate_episode_metrics(v) for k, v in sorted(by_style.items())},
            "errors": errors,
        }
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps({**summary, "results": results}, indent=2), encoding="utf-8")
            logger.info("Saved full evaluation report -> %s", args.output)
        print(json.dumps(summary, indent=2))
        return 0 if not errors else 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

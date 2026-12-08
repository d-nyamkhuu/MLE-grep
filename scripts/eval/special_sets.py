#!/usr/bin/env python3
"""Evaluate a model on a special held-out set: data/eval/unans_64.jsonl (L1-L4 unanswerable, the model should
abstain) or data/eval/partial_18.jsonl (L5 compound partial). Used by scripts/evaluate.py."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # run without installing
from mle_grep_env.checkout_pool import CheckoutPool
from mle_grep_env.dataloader import TrainingSample
from mle_grep_env.env import MLEgrepEnv, run_openai_rollout
from mle_grep_env.llm import make_client
from mle_grep_env.reward import REWARD_PRESETS, RewardConfig
from mle_grep_env.utils import aggregate_episode_metrics, iter_jsonl


def load_tasks(path: Path, max_turns: int) -> list[tuple[TrainingSample, str]]:
    """One JSON object per line: `TrainingSample` fields plus `archetype`."""
    out: list[tuple[TrainingSample, str]] = []
    for row in iter_jsonl(path):
        archetype = str(row.pop("archetype", "unknown"))
        out.append((TrainingSample(**{**row, "max_turns": max_turns}), archetype))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--repos-dir", type=Path, default=Path("data/repos"))
    ap.add_argument("--pool-dir", type=Path, default=Path("/dev/shm/mle_grep_pool"))
    ap.add_argument("--base-url", default=None, help="Default: $OPENAI_BASE_URL")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=None, help="Default: $OPENAI_API_KEY")
    ap.add_argument("--reward-preset", default="stage3_dense", choices=REWARD_PRESETS)
    ap.add_argument("--max-turns", type=int, default=15)
    ap.add_argument("--max-tokens", type=int, default=1536, help="Max tokens per turn (0 = omit/unlimited)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--chat-template-kwargs", default=None)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    items = load_tasks(args.data, args.max_turns)
    items.sort(key=lambda it: (it[0].repo, it[0].base_commit, it[0].task_id))
    reward_cfg = RewardConfig.from_preset(args.reward_preset)
    max_tokens = args.max_tokens if args.max_tokens and args.max_tokens > 0 else None
    chat_tpl = json.loads(args.chat_template_kwargs) if args.chat_template_kwargs else None

    pool = CheckoutPool(repos_dir=args.repos_dir, mount_dir=args.pool_dir, max_entries=max(32, args.concurrency + 8))
    client = make_client(args.base_url, args.api_key, timeout=180.0)
    t0 = time.monotonic()

    def _run_one(sample: TrainingSample, archetype: str) -> dict[str, Any]:
        env = MLEgrepEnv(pool=pool, max_turns=args.max_turns, max_parallel_calls=8, reward_cfg=reward_cfg)
        res = run_openai_rollout(
            env=env,
            sample=sample,
            client=client,
            model=args.model,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=max_tokens,
            chat_template_kwargs=chat_tpl,
        )
        res["archetype"] = archetype
        return res

    results: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        with ThreadPoolExecutor(max_workers=min(args.concurrency, max(1, len(items)))) as tp:
            futs = {tp.submit(_run_one, s, arch): s for s, arch in items}
            for fut in as_completed(futs):
                s = futs[fut]
                try:
                    results.append(fut.result())
                except Exception as exc:
                    errors.append(f"{s.task_id}: {exc}")
    finally:
        client.close()
        pool.clear()

    by_arch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_arch[r["archetype"]].append(r)
        by_repo[r["repo"]].append(r)

    summary = {
        "model": args.model,
        "data": str(args.data),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "completed": len(results),
        "errors_count": len(errors),
        "overall": aggregate_episode_metrics(results),
        "by_archetype": {k: aggregate_episode_metrics(v) for k, v in sorted(by_arch.items())},
        "by_repo": {k: aggregate_episode_metrics(v) for k, v in sorted(by_repo.items())},
        "errors": errors,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({**summary, "results": results}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

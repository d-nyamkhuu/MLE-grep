"""veRL multi-turn GRPO integration for MLE-grep.

Provides:
1. `get_shared_pool` — the process-wide `/dev/shm` checkout pool used by `MLEgrepAgentLoop`.
2. `compute_score` — veRL `custom_reward_function`; scores the episode info `MLEgrepAgentLoop` reports.
3. `prepare_verl_parquet`, `build_verl_row`, `interleave_repo_clusters` — veRL RLHFDataset Parquet export.
"""

from __future__ import annotations

import dataclasses
import json
import random
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from mle_grep_env.checkout_pool import CheckoutPool
from mle_grep_env.dataloader import DataLoaderConfig, MLEgrepDataset
from mle_grep_env.reward import RewardConfig, compute_reward
from mle_grep_env.tool_schemas import get_profile
from mle_grep_env.tools import ReadSpan

_POOL_LOCK = threading.Lock()
_SHARED_POOLS: dict[tuple[str, str], CheckoutPool] = {}


def get_shared_pool(
    repos_dir: str | Path = "data/repos",
    mount_dir: str | Path | None = None,
    max_entries: int = 32,
) -> CheckoutPool:
    """Return a process-wide `/dev/shm` CheckoutPool so GRPO group rollouts share snapshots."""
    rdir = str(Path(repos_dir).resolve())
    mdir = str(Path(mount_dir).resolve()) if mount_dir is not None else ""
    key = (rdir, mdir)
    with _POOL_LOCK:
        pool = _SHARED_POOLS.get(key)
        if pool is None:
            pool = CheckoutPool(repos_dir=Path(rdir), mount_dir=Path(mdir) if mdir else None, max_entries=max_entries)
            _SHARED_POOLS[key] = pool
        return pool


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
) -> float:
    """veRL `custom_reward_function.name=compute_score` entrypoint."""
    info = extra_info or {}
    gt = ground_truth if isinstance(ground_truth, dict) else json.loads(ground_truth)
    gt_files = list(gt.get("gt_files") or [])
    gt_spans = list(gt.get("gt_spans") or [])
    neutral_files = list(gt.get("neutral_files") or [])
    cfg = RewardConfig.from_env()

    if "submitted_spans" in info:
        read_spans = [
            rs if isinstance(rs, ReadSpan) else ReadSpan(file=rs["file"], start=int(rs["start"]), end=int(rs["end"]))
            for rs in (info.get("read_spans") or [])
        ]
        bd = compute_reward(
            predicted_spans=info.get("submitted_spans") or [],
            gt_files=gt_files,
            gt_spans=gt_spans,
            neutral_files=neutral_files,
            read_spans=read_spans,
            turns_used=max(1, int(info.get("turns_used", 1))),
            duplicate_calls=int(info.get("duplicate_calls", 0)),
            malformed_calls=int(info.get("malformed_calls", 0)),
            did_submit=bool(info.get("did_submit", info.get("submitted_spans") is not None)),
            explore_calls=int(info.get("effective_explore_calls", info.get("explore_calls", 0))),
            read_calls=int(info.get("effective_read_calls", info.get("read_calls", len(read_spans)))),
            grep_returned_hits=bool(info.get("effective_grep_returned_hits", info.get("grep_returned_hits", False))),
            cfg=cfg,
        )
        return float(bd.total_reward)

    raise RuntimeError(
        "compute_score was called without the episode's `submitted_spans`. MLE-grep rewards are computed by "
        "MLEgrepEnv inside MLEgrepAgentLoop; check that actor_rollout_ref.rollout.agent.default_agent_loop is mle_grep_agent."
    )


def format_user_prompt(repo: str, prompt: str, variant: int = 0) -> str:
    """Render the user prompt with diverse realistic wrappers to prevent template overfitting."""
    wrappers = (
        f"Repository: {repo}\n\n{prompt}",
        f"Repo: {repo}\n{prompt}",
        f"Codebase: {repo}\n\nTask:\n{prompt}",
        f"[{repo}] {prompt}",
        f"{prompt}\n\n(Repository: {repo})",
        prompt,
    )
    return wrappers[int(variant) % len(wrappers)]


def interleave_repo_clusters(
    items: Sequence[Any],
    *,
    key_repo: Any = lambda s: s.repo,
    key_sort: Any = lambda s: (s.base_commit, s.task_id),
    cluster_size: int = 4,
    seed: int = 42,
) -> list[Any]:
    """Group items into `(repo, commit)` mini-clusters of `cluster_size` and shuffle clusters across repos."""
    by_repo: dict[str, list[Any]] = {}
    for item in items:
        by_repo.setdefault(str(key_repo(item)), []).append(item)
    csz = max(1, int(cluster_size))
    clusters: list[list[Any]] = []
    for repo_items in by_repo.values():
        repo_items.sort(key=key_sort)
        for i in range(0, len(repo_items), csz):
            clusters.append(repo_items[i : i + csz])
    random.Random(seed).shuffle(clusters)
    return [item for cl in clusters for item in cl]


def build_verl_row(
    *,
    idx: int,
    task_id: str,
    repo: str,
    base_commit: str,
    language: str,
    prompt_text: str,
    harness_profile: str,
    query_source_col: str,
    hint_type: str,
    gt_files: list[str],
    gt_spans: list[dict[str, Any]],
    neutral_files: list[str],
    max_turns: int,
    max_parallel_calls: int,
    max_total_calls: int | None,
    system_prompt_variant: int = 0,
    user_wrapper_variant: int = 0,
    reward_cfg: RewardConfig = RewardConfig(),
    data_source: str = "mle_grep",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one veRL RLHFDataset Parquet row; the prompt and tools match `MLEgrepEnv.reset` under `reward_cfg`."""
    prof = get_profile(harness_profile)
    stage3 = not reward_cfg.teacher
    sys_prompt = prof.build_system_prompt(
        max_turns=max_turns,
        max_parallel_calls=max_parallel_calls,
        max_total_calls=max_total_calls,
        prompt_variant=system_prompt_variant,
        stage3=stage3,
        max_submit_files=reward_cfg.max_submit_files,
    )
    user_msg = format_user_prompt(repo, prompt_text, variant=user_wrapper_variant)
    gt_obj: dict[str, Any] = {
        "repo": repo,
        "base_commit": base_commit,
        "harness_profile": harness_profile,
        "gt_files": gt_files,
        "gt_spans": gt_spans,
        "neutral_files": neutral_files,
        "max_turns": max_turns,
        "max_parallel_calls": max_parallel_calls,
        "max_total_calls": max_total_calls,
    }
    tools = prof.get_openai_tools(stage3=stage3)
    tools_kwargs = {t["function"]["name"]: {"create_kwargs": gt_obj} for t in tools}

    extra_info: dict[str, Any] = {
        "index": idx,
        "task_id": task_id,
        "repo": repo,
        "base_commit": base_commit,
        "language": language,
        "harness_profile": harness_profile,
        "query_source_col": query_source_col,
        "hint_type": hint_type,
        "max_turns": max_turns,
        "max_parallel_calls": max_parallel_calls,
        "max_total_calls": max_total_calls if max_total_calls is not None else -1,
        "tools_kwargs": json.dumps(tools_kwargs),
    }
    if stage3:
        extra_info["is_unanswerable"] = len(gt_files) == 0
    if extra_meta:
        extra_info.update(extra_meta)

    return {
        "data_source": data_source,
        "prompt": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ],
        "ability": "code_localization",
        "reward_model": {"style": "rule", "ground_truth": json.dumps(gt_obj)},
        "extra_info": extra_info,
    }


def prepare_verl_parquet(
    input_path: Path,
    output_path: Path,
    *,
    epoch: int = 0,
    cfg: DataLoaderConfig = DataLoaderConfig(),
    profiles: Sequence[str] | None = None,
    default_max_turns: int = 5,
    default_max_parallel_calls: int = 8,
    limit: int | None = None,
    cluster_interleave: bool = False,
    cluster_size: int = 4,
) -> int:
    """Export an MLE-grep Parquet/JSONL split to veRL's standard RLHFDataset Parquet format."""
    if profiles is not None:
        cfg = dataclasses.replace(cfg, profiles=tuple(profiles))
    ds = MLEgrepDataset(input_path, cfg)
    n = len(ds) if limit is None or limit <= 0 else min(limit, len(ds))
    samples = [ds.get_sample(i, epoch=epoch) for i in range(n)]

    if cluster_interleave:
        samples = interleave_repo_clusters(samples, cluster_size=cluster_size, seed=cfg.seed + epoch * 9973)
    else:
        samples.sort(key=lambda s: (s.repo, s.base_commit, s.task_id))

    verl_rows = [
        build_verl_row(
            idx=idx,
            task_id=s.task_id,
            repo=s.repo,
            base_commit=s.base_commit,
            language=s.language,
            prompt_text=s.prompt,
            harness_profile=s.harness_profile,
            query_source_col=s.query_source_col,
            hint_type=s.hint_type,
            gt_files=s.gt_files,
            gt_spans=s.gt_spans,
            neutral_files=s.neutral_files,
            max_turns=s.max_turns if s.max_turns is not None else default_max_turns,
            max_parallel_calls=s.max_parallel_calls if s.max_parallel_calls is not None else default_max_parallel_calls,
            max_total_calls=s.max_total_calls,
            system_prompt_variant=s.system_prompt_variant,
            user_wrapper_variant=s.user_wrapper_variant,
        )
        for idx, s in enumerate(samples)
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(verl_rows), output_path, compression="zstd")
    return len(verl_rows)

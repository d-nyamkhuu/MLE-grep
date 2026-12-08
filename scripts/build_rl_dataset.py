#!/usr/bin/env python3
"""Build the Stage 3 RL train and validation sets (`data/rl/train.parquet`, `data/rl/val.parquet`).

Train set:
- Answerable tasks: denoised training tasks (denoise.py) that the teacher found (`f1_file > 0`, rollouts.py) and that
  have a difficulty tier (difficulty_tiers.py). The tier becomes `curriculum_tier` for the curriculum sampler. Harder query
  styles (`query_noisy_casual`, `query_terse_ide`) are upweighted when a paraphrase is picked, except for easy
  tasks.
- Unanswerable tasks (L1-L4 generators): about 11% of rows, spread evenly through the epoch.
- Rows come in shuffled 4-task `(repo, commit)` clusters, so every prefix of the epoch stays balanced across
  repos while checkouts are reused.
- Every row gets a random harness, turn budget and parallel-call budget.

Validation set: 98 answerable tasks from `data/eval/val_100.parquet` plus 14 unanswerable ones, 16 per harness,
disjoint from train.

Prompts and tool schemas match `MLEgrepEnv.reset()` under the Stage 3 reward.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing
from mle_grep_env.dataloader import DataLoaderConfig, MLEgrepDataset
from mle_grep_env.integrations.verl_adapter import build_verl_row
from mle_grep_env.reward import RewardConfig
from mle_grep_env.tool_schemas import PROFILES
from mle_grep_env.utils import PARAPHRASE_STYLE_COLUMNS, load_jsonl, stratified_round_robin

HARD_STYLES = frozenset({"query_noisy_casual", "query_terse_ide"})


def _pick_weighted_style(row: dict[str, Any], rng: random.Random, hard_weight: float, raw_tb_ratio: float) -> str | None:
    if not bool(row.get("paths_scrubbed", True)) and rng.random() < raw_tb_ratio:
        return "query"
    avail = [c for c in PARAPHRASE_STYLE_COLUMNS if isinstance(row.get(c), str) and row[c].strip()]
    if not avail:
        return "query"
    weights = [hard_weight if c in HARD_STYLES else 1.0 for c in avail]
    return rng.choices(avail, weights=weights, k=1)[0]


def _round_robin_repo_clusters(
    items: list[tuple[Any, str]],
    *,
    cluster_size: int = 4,
    seed: int = 2026,
) -> list[tuple[Any, str]]:
    """Build 4-task `(repo, commit)` clusters per repo and emit round-by-round across all repos.

    Guarantees both `/dev/shm` CheckoutPool locality AND near-exact 36-repo balance across any prefix.
    """
    rng = random.Random(seed)
    by_repo: dict[str, list[tuple[Any, str]]] = defaultdict(list)
    for item in items:
        by_repo[item[0].repo].append(item)

    repo_clusters: dict[str, list[list[tuple[Any, str]]]] = {}
    csz = max(1, int(cluster_size))
    for repo in sorted(by_repo):
        r_items = by_repo[repo]
        r_items.sort(key=lambda it: (it[0].base_commit, it[0].task_id))
        clusters = [r_items[i : i + csz] for i in range(0, len(r_items), csz)]
        rng.shuffle(clusters)
        repo_clusters[repo] = clusters

    max_rounds = max((len(cls) for cls in repo_clusters.values()), default=0)
    repo_names = sorted(repo_clusters)
    out: list[tuple[Any, str]] = []
    for r_idx in range(max_rounds):
        round_repos = [r for r in repo_names if r_idx < len(repo_clusters[r])]
        rng.shuffle(round_repos)
        for repo in round_repos:
            out.extend(repo_clusters[repo][r_idx])
    return out


def _stratified_sample_unans(rows: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_repo[str(r["repo"])].append(r)
    for rlist in by_repo.values():
        rng.shuffle(rlist)
    return stratified_round_robin(by_repo, min(count, len(rows)))


def _build_stage3_row(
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
    user_wrapper_variant: int,
    data_source: str,
    difficulty_tier: str,
    curriculum_tier: str,
    luna_span_score: float,
    archetype: str,
) -> dict[str, Any]:
    row = build_verl_row(
        idx=idx,
        task_id=task_id,
        repo=repo,
        base_commit=base_commit,
        language=language,
        prompt_text=prompt_text,
        harness_profile=harness_profile,
        query_source_col=query_source_col,
        hint_type=hint_type,
        gt_files=gt_files,
        gt_spans=gt_spans,
        neutral_files=neutral_files,
        max_turns=max_turns,
        max_parallel_calls=max_parallel_calls,
        max_total_calls=max_total_calls,
        system_prompt_variant=0,
        user_wrapper_variant=user_wrapper_variant,
        reward_cfg=RewardConfig.stage3_dense(),
        data_source=data_source,
        extra_meta={
            "difficulty_tier": difficulty_tier,
            "curriculum_tier": curriculum_tier,
            "luna_span_score": float(luna_span_score),
            "archetype": archetype,
            "n_gt_files": len(gt_files),
        },
    )
    row["curriculum_tier"] = curriculum_tier
    return row


def main() -> None:
    p = argparse.ArgumentParser(description="Export clean repo-balanced Stage 3 DAPO train & val veRL Parquets.")
    p.add_argument("--denoised-parquet", type=Path, default=Path("data/denoised/train.parquet"))
    p.add_argument("--drop-ids-json", type=Path, default=Path("data/denoised/drop_ids.json"))
    p.add_argument("--teacher-rollouts", type=Path, default=Path("data/rollouts/teacher_train.jsonl"))
    p.add_argument("--tiers-jsonl", type=Path, default=Path("data/tiers.jsonl"))
    p.add_argument("--val-parquet", type=Path, default=Path("data/eval/val_100.parquet"))
    p.add_argument("--val-ans-count", type=int, default=98, help="Number of answerable val rows (98 = 14/harness across all 7 harnesses)")
    p.add_argument("--val-unans-count", type=int, default=14, help="Number of disjoint L1-L4 unanswerable val rows (14 = 2/harness across all 7 harnesses)")
    p.add_argument("--unans-l12-jsonl", type=Path, default=Path("data/unanswerable/l12_train.jsonl"))
    p.add_argument("--unans-l3-jsonl", type=Path, default=Path("data/unanswerable/l3_train.jsonl"))
    p.add_argument("--unans-l4-jsonl", type=Path, default=Path("data/unanswerable/l4_train.jsonl"))
    p.add_argument("--unans-val-jsonl", type=Path, default=Path("data/unanswerable/val.jsonl"))
    p.add_argument("--out-dir", type=Path, default=Path("data/rl"), help="Writes train.parquet and val.parquet here")
    p.add_argument("--hard-style-weight", type=float, default=1.6, help="Relative weight for query_noisy_casual and query_terse_ide")
    p.add_argument("--turn-budgets", type=str, default="8,10,12")
    p.add_argument("--val-max-turns", type=int, default=8)
    p.add_argument("--n-unans-l12", type=int, default=108)
    p.add_argument("--n-unans-l3", type=int, default=126)
    p.add_argument("--n-unans-l4", type=int, default=186)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    rng = random.Random(args.seed)
    all_profiles = tuple(PROFILES.keys())
    turn_choices = tuple(int(x.strip()) for x in args.turn_budgets.split(",") if x.strip())
    par_choices = (4, 6, 8)
    tot_choices: tuple[int | None, ...] = (None, 24, 32, 48)

    # 1. Load noisy drop list, sol-verified positive task IDs, and luna difficulty tiers + scores
    noisy_ids = set(json.loads(args.drop_ids_json.read_text(encoding="utf-8")))
    sol_pos_ids: set[str] = set()
    for row in load_jsonl(args.teacher_rollouts):
        if float((row.get("reward") or {}).get("f1_file", 0.0)) > 0.0:
            sol_pos_ids.add(str(row["task_id"]))

    tier_by_id: dict[str, str] = {}
    luna_span_by_id: dict[str, float] = {}
    for row in load_jsonl(args.tiers_jsonl):
        tid = str(row["task_id"])
        tier_by_id[tid] = str(row.get("tier") or "")
        luna_span_by_id[tid] = float(row.get("luna_span_score", -1.0))

    # 2. Load denoised v2 answerable dataset and filter to clean + sol-verified
    train_cfg = DataLoaderConfig(
        seed=args.seed,
        raw_traceback_ratio=0.10,
        dir_hint_ratio=0.08,
        neutral_anchor_ratio=0.06,
        profiles=all_profiles,
        vary_budgets=True,
        randomize_prompt_templates=True,
        max_turns_choices=turn_choices,
        max_parallel_calls_choices=par_choices,
        max_total_calls_choices=tot_choices,
    )
    ds = MLEgrepDataset(args.denoised_parquet, train_cfg)

    by_repo_indices: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(ds.rows):
        tid = str(row["task_id"])
        if tid in noisy_ids or tid not in sol_pos_ids:
            continue
        if tid not in tier_by_id:  # only tasks with a difficulty tier from difficulty_tiers.py
            continue
        by_repo_indices[str(row["repo"])].append(i)

    # 3. Selection: every clean, tiered task, shuffled within its repo
    selected_ans: list[tuple[Any, str]] = []
    for repo in sorted(by_repo_indices):
        picked_for_repo = list(by_repo_indices[repo])
        rng.shuffle(picked_for_repo)
        for idx in picked_for_repo:
            row = ds.rows[idx]
            tid = str(row["task_id"])
            raw_tier = tier_by_id.get(tid, "unmined")
            style_rng = random.Random(
                int.from_bytes(hashlib.sha256(f"{args.seed}:style:{tid}".encode()).digest()[:8], "big")
            )
            eff_hard_weight = 1.0 if raw_tier == "easy" else args.hard_style_weight
            chosen_style = _pick_weighted_style(row, style_rng, eff_hard_weight, train_cfg.raw_traceback_ratio)
            sample = ds.get_sample(idx, epoch=0, style_override=chosen_style)
            selected_ans.append((sample, raw_tier))

    ans_ordered = _round_robin_repo_clusters(selected_ans, cluster_size=4, seed=args.seed + 7)

    # 4. Split L1-L4 unanswerables strictly disjointly between val (16) and train (420), zero L5
    l12_train_all = load_jsonl(args.unans_l12_jsonl)
    l3_all = load_jsonl(args.unans_l3_jsonl)
    l4_all = load_jsonl(args.unans_l4_jsonl)
    l12_val_orig = load_jsonl(args.unans_val_jsonl)

    rng_split = random.Random(args.seed + 55)
    l3_shuf, l4_shuf = list(l3_all), list(l4_all)
    rng_split.shuffle(l3_shuf)
    rng_split.shuffle(l4_shuf)
    val_l3, l3_train_pool = l3_shuf[:4], l3_shuf[4:]
    val_l4, l4_train_pool = l4_shuf[:6], l4_shuf[6:]

    unans_train_pool = (
        _stratified_sample_unans(l12_train_all, args.n_unans_l12, args.seed + 11)
        + _stratified_sample_unans(l3_train_pool, args.n_unans_l3, args.seed + 12)
        + _stratified_sample_unans(l4_train_pool, args.n_unans_l4, args.seed + 13)
    )
    rng.shuffle(unans_train_pool)

    # 5. Interleave answerable and L1-L4 unanswerable rows evenly across training steps
    merged_train_rows: list[dict[str, Any]] = []
    n_ans, n_un = len(ans_ordered), len(unans_train_pool)
    un_ptr = 0
    for a_i, (s, tier_tag) in enumerate(ans_ordered):
        cur_tier = "hard" if tier_tag == "gold_hard" else (tier_tag if tier_tag in ("easy", "medium") else "medium")
        merged_train_rows.append(
            _build_stage3_row(
                idx=len(merged_train_rows),
                task_id=s.task_id,
                repo=s.repo,
                base_commit=s.base_commit,
                language=s.language,
                prompt_text=s.prompt,
                harness_profile=s.harness_profile,
                query_source_col=s.query_source_col,
                hint_type=s.hint_type,
                gt_files=list(s.gt_files),
                gt_spans=list(s.gt_spans),
                neutral_files=list(s.neutral_files),
                max_turns=s.max_turns or 8,
                max_parallel_calls=s.max_parallel_calls or 8,
                max_total_calls=s.max_total_calls,
                user_wrapper_variant=s.user_wrapper_variant,
                data_source="mle_grep",
                difficulty_tier=tier_tag,
                curriculum_tier=cur_tier,
                luna_span_score=luna_span_by_id.get(s.task_id, -1.0),
                archetype="",
            )
        )
        # Bresenham-style even interleaving so every batch gets ~10% unanswerables
        target_un = ((a_i + 1) * n_un) // max(1, n_ans)
        while un_ptr < target_un and un_ptr < n_un:
            u = unans_train_pool[un_ptr]
            prof_name = all_profiles[un_ptr % len(all_profiles)]
            un_ptr += 1
            merged_train_rows.append(
                _build_stage3_row(
                    idx=len(merged_train_rows),
                    task_id=str(u["task_id"]),
                    repo=str(u["repo"]),
                    base_commit=str(u["base_commit"]),
                    language=str(u.get("language") or "python"),
                    prompt_text=str(u["query"]),
                    harness_profile=prof_name,
                    query_source_col=str(u.get("query_style") or u.get("style") or "unans"),
                    hint_type="none",
                    gt_files=[],
                    gt_spans=[],
                    neutral_files=[],
                    max_turns=rng.choice(turn_choices),
                    max_parallel_calls=rng.choice(par_choices),
                    max_total_calls=rng.choice(tot_choices),
                    user_wrapper_variant=rng.randrange(6),
                    data_source="mle_grep",
                    difficulty_tier="unanswerable",
                    curriculum_tier="unans",
                    luna_span_score=-1.0,
                    archetype=str(u.get("archetype") or ""),
                )
            )

    # 6. Build clean 7-harness Stage 3 live validation Parquet (98 ans + 14 L1-L4 unans = 112, exact 16/harness)
    val_ds = MLEgrepDataset(
        args.val_parquet,
        DataLoaderConfig(
            seed=42,
            raw_traceback_ratio=0.0,
            dir_hint_ratio=0.0,
            neutral_anchor_ratio=0.0,
            profiles=all_profiles,
            vary_budgets=False,
            randomize_prompt_templates=False,
        ),
    )
    val_rows: list[dict[str, Any]] = []
    n_val_ans = min(args.val_ans_count, len(val_ds))
    for i in range(n_val_ans):
        s = val_ds.get_sample(i, epoch=0)
        prof_name = all_profiles[i % len(all_profiles)]
        val_rows.append(
            _build_stage3_row(
                idx=len(val_rows),
                task_id=s.task_id,
                repo=s.repo,
                base_commit=s.base_commit,
                language=s.language,
                prompt_text=s.prompt,
                harness_profile=prof_name,
                query_source_col=s.query_source_col,
                hint_type="none",
                gt_files=list(s.gt_files),
                gt_spans=list(s.gt_spans),
                neutral_files=list(s.neutral_files),
                max_turns=args.val_max_turns,
                max_parallel_calls=8,
                max_total_calls=None,
                user_wrapper_variant=0,
                data_source="mle_grep_ans",
                difficulty_tier="val_ans",
                curriculum_tier="val_ans",
                luna_span_score=-1.0,
                archetype="",
            )
        )

    val_unans_blend = (l12_val_orig[:4] + val_l3[:4] + val_l4[:6])[: args.val_unans_count]
    for u_i, u in enumerate(val_unans_blend):
        prof_name = all_profiles[u_i % len(all_profiles)]
        val_rows.append(
            _build_stage3_row(
                idx=len(val_rows),
                task_id=str(u["task_id"]),
                repo=str(u["repo"]),
                base_commit=str(u["base_commit"]),
                language=str(u.get("language") or "python"),
                prompt_text=str(u["query"]),
                harness_profile=prof_name,
                query_source_col=str(u.get("query_style") or u.get("style") or "unans"),
                hint_type="none",
                gt_files=[],
                gt_spans=[],
                neutral_files=[],
                max_turns=args.val_max_turns,
                max_parallel_calls=8,
                max_total_calls=None,
                user_wrapper_variant=0,
                data_source="mle_grep_unans",
                difficulty_tier="unanswerable",
                curriculum_tier="unans",
                luna_span_score=-1.0,
                archetype=str(u.get("archetype") or ""),
            )
        )

    # 7. Write both Parquets and verify disjointness
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_out = args.out_dir / "train.parquet"
    val_out = args.out_dir / "val.parquet"
    pq.write_table(pa.Table.from_pylist(merged_train_rows), train_out, compression="zstd")
    pq.write_table(pa.Table.from_pylist(val_rows), val_out, compression="zstd")

    tr_tids = [r["extra_info"]["task_id"] for r in merged_train_rows]
    va_tids = [r["extra_info"]["task_id"] for r in val_rows]
    assert len(tr_tids) == len(set(tr_tids)), "Duplicate task_id in train!"
    assert len(va_tids) == len(set(va_tids)), "Duplicate task_id in val!"
    assert not (set(tr_tids) & set(va_tids)), "Train/val task_id overlap detected!"

    ans_extras = [r["extra_info"] for r in merged_train_rows if not r["extra_info"]["is_unanswerable"]]
    un_extras = [r["extra_info"] for r in merged_train_rows if r["extra_info"]["is_unanswerable"]]
    ans_repo_c = Counter(e["repo"] for e in ans_extras)
    print(
        f"TRAIN ({train_out}): {len(merged_train_rows)} rows ({len(merged_train_rows) // 16} steps @ bs=16) | "
        f"ans={len(ans_extras)} (repos={len(ans_repo_c)}, min={min(ans_repo_c.values())}, max={max(ans_repo_c.values())}) | "
        f"unans={len(un_extras)} ({100 * len(un_extras) / len(merged_train_rows):.1f}%)"
    )
    print("  ans n_gt>=2 :", f"{sum(1 for e in ans_extras if e['n_gt_files'] >= 2)}/{len(ans_extras)} ({100 * sum(1 for e in ans_extras if e['n_gt_files'] >= 2) / len(ans_extras):.1f}%)")
    print("  ans tiers   :", dict(Counter(e["difficulty_tier"] for e in ans_extras)))
    print("  ans styles  :", dict(Counter(e["query_source_col"] for e in ans_extras)))
    print("  all harness :", dict(Counter(r["extra_info"]["harness_profile"] for r in merged_train_rows)))
    print("  all turns   :", dict(sorted(Counter(r["extra_info"]["max_turns"] for r in merged_train_rows).items())))
    print("  unans arch  :", dict(Counter(e["archetype"] for e in un_extras)))
    print(f"VAL   ({val_out}): {len(val_rows)} rows | ans={sum(1 for r in val_rows if not r['extra_info']['is_unanswerable'])} | unans={sum(1 for r in val_rows if r['extra_info']['is_unanswerable'])}")


if __name__ == "__main__":
    main()

"""End-to-end dataset builder and integrity validator."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, TypeVar

from mle_grep_data.ast_spans import ASTSpanSnapper, detect_language
from mle_grep_data.config import PipelineConfig, RepoConfig
from mle_grep_data.diff_parser import filter_patch, parse_unified_diff
from mle_grep_data.imports import resolve_neutral_files
from mle_grep_data.repos import BareRepoManager
from mle_grep_data.sanitizer import is_low_signal_pr_header, sanitize_pr_query
from mle_grep_env.utils import atomic_write_text, iter_jsonl

logger = logging.getLogger(__name__)
T = TypeVar("T")


def _run_process_pool(fn: Callable[..., T], arg_tuples: Sequence[tuple[Any, ...]], workers: int) -> list[T]:
    eff = max(1, min(workers, len(arg_tuples) or 1))
    if eff == 1:
        return [fn(*args) for args in arg_tuples]
    with ProcessPoolExecutor(max_workers=eff) as pool:
        return [fut.result() for fut in as_completed([pool.submit(fn, *args) for args in arg_tuples])]


def _process_repo_to_temp(
    repo: RepoConfig,
    cfg: PipelineConfig,
    use_unlinked: bool,
    is_holdout: bool,
    tmp_dir: Path,
) -> tuple[str, Path | None, Path | None, dict[str, Any]]:
    """Worker-friendly per-repo processor writing per-repo shards before final merge."""
    raw_path = cfg.paths.raw_dir / f"{repo.slug}_prs.jsonl"
    repo_mgr = BareRepoManager(cfg.paths.repos_dir)
    if not raw_path.exists():
        logger.warning("Raw PR cache missing for %s (%s); skipping.", repo.name, raw_path)
        return repo.name, None, None, {}
    if not repo_mgr.bare_path(repo.name).exists():
        logger.warning("Bare repo missing for %s (%s); skipping.", repo.name, repo_mgr.bare_path(repo.name))
        return repo.name, None, None, {}

    ds_part = tmp_dir / f"{repo.slug}.dataset.jsonl"
    audit_part = tmp_dir / f"{repo.slug}.audit.jsonl"
    with ds_part.open("w", encoding="utf-8") as ds_fh, audit_part.open("w", encoding="utf-8") as audit_fh:
        stat = _process_repo(
            repo=repo,
            raw_path=raw_path,
            repo_mgr=repo_mgr,
            snapper=ASTSpanSnapper(),
            cfg=cfg,
            use_unlinked=use_unlinked,
            is_holdout=is_holdout,
            ds_fh=ds_fh,
            audit_fh=audit_fh,
        )
    logger.info("%s: %d kept / %d raw PRs", repo.name, stat["kept"], stat["raw_prs"])
    return repo.name, ds_part, audit_part, stat


def build_dataset(
    cfg: PipelineConfig,
    repos: Sequence[RepoConfig],
    output_dir: Path | None = None,
    include_unlinked_prs: bool | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Process cached raw PRs + local bare git clones into RL JSONL dataset + audit + stats."""
    out_dir = output_dir or cfg.paths.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = out_dir / "dataset.jsonl"
    audit_path = out_dir / "audit.jsonl"
    stats_path = out_dir / "stats.json"

    use_unlinked = cfg.fetch.include_unlinked_prs if include_unlinked_prs is None else include_unlinked_prs
    holdouts_lower = {r.lower() for r in cfg.eval_holdout_repos}

    total_stats: dict[str, Any] = {
        "total_raw_prs": 0,
        "total_kept": 0,
        "query_types": Counter(),
        "languages": Counter(),
        "drop_reasons": Counter(),
        "paths_scrubbed_count": 0,
        "symbols_scrubbed_count": 0,
        "impl_sections_stripped_count": 0,
        "sum_gt_files": 0,
        "sum_gt_spans": 0,
        "sum_neutral_files": 0,
        "per_repo": {},
    }

    with tempfile.TemporaryDirectory(prefix=".shards_", dir=out_dir) as tmp_str:
        shards_dir = Path(tmp_str)
        job_args = [(repo, cfg, use_unlinked, repo.name.lower() in holdouts_lower, shards_dir) for repo in repos]
        results_by_repo = {
            rname: (ds_p, au_p, stat) for rname, ds_p, au_p, stat in _run_process_pool(_process_repo_to_temp, job_args, workers)
        }

        ds_tmp = dataset_path.with_suffix(".jsonl.tmp")
        audit_tmp = audit_path.with_suffix(".jsonl.tmp")
        with ds_tmp.open("w", encoding="utf-8") as ds_fh, audit_tmp.open("w", encoding="utf-8") as audit_fh:
            for repo in repos:
                ds_p, au_p, repo_stat = results_by_repo.get(repo.name, (None, None, {}))
                if not repo_stat or ds_p is None or au_p is None:
                    continue
                with ds_p.open("r", encoding="utf-8") as src_ds, au_p.open("r", encoding="utf-8") as src_au:
                    shutil.copyfileobj(src_ds, ds_fh)
                    shutil.copyfileobj(src_au, audit_fh)

                total_stats["total_raw_prs"] += repo_stat["raw_prs"]
                total_stats["total_kept"] += repo_stat["kept"]
                for counter_key in ("query_types", "languages", "drop_reasons"):
                    total_stats[counter_key].update(repo_stat[counter_key])
                for sum_key in (
                    "paths_scrubbed_count",
                    "symbols_scrubbed_count",
                    "impl_sections_stripped_count",
                    "sum_gt_files",
                    "sum_gt_spans",
                    "sum_neutral_files",
                ):
                    total_stats[sum_key] += repo_stat[sum_key]
                total_stats["per_repo"][repo.name] = repo_stat

        ds_tmp.replace(dataset_path)
        audit_tmp.replace(audit_path)

    kept = total_stats["total_kept"]
    summary = {
        "dataset_path": str(dataset_path),
        "audit_path": str(audit_path),
        "total_raw_prs": total_stats["total_raw_prs"],
        "total_kept": kept,
        "keep_rate": round(kept / total_stats["total_raw_prs"], 4) if total_stats["total_raw_prs"] else 0.0,
        "query_types": dict(total_stats["query_types"]),
        "languages": dict(total_stats["languages"]),
        "drop_reasons": dict(total_stats["drop_reasons"].most_common()),
        "paths_scrubbed_ratio": round(total_stats["paths_scrubbed_count"] / kept, 4) if kept else 0.0,
        "symbols_scrubbed_count": total_stats["symbols_scrubbed_count"],
        "impl_sections_stripped_count": total_stats["impl_sections_stripped_count"],
        "avg_gt_files": round(total_stats["sum_gt_files"] / kept, 2) if kept else 0.0,
        "avg_gt_spans": round(total_stats["sum_gt_spans"] / kept, 2) if kept else 0.0,
        "avg_neutral_files": round(total_stats["sum_neutral_files"] / kept, 2) if kept else 0.0,
        "per_repo": total_stats["per_repo"],
    }
    atomic_write_text(stats_path, json.dumps(summary, indent=2))
    logger.info(
        "Dataset build complete: %d kept / %d raw PRs (%.1f%%) -> %s",
        kept, total_stats["total_raw_prs"], summary["keep_rate"] * 100.0, dataset_path,
    )
    return summary


def _process_repo(
    repo: RepoConfig,
    raw_path: Path,
    repo_mgr: BareRepoManager,
    snapper: ASTSpanSnapper,
    cfg: PipelineConfig,
    use_unlinked: bool,
    is_holdout: bool,
    ds_fh: Any,
    audit_fh: Any,
) -> dict[str, Any]:
    raw_count = kept = scrubbed = sym_scrubbed = impl_stripped = sum_gt_files = sum_gt_spans = sum_neutral_files = 0
    qtypes: Counter[str] = Counter()
    langs: Counter[str] = Counter()
    drops: Counter[str] = Counter()
    seen_pr_numbers: set[Any] = set()

    for pr in iter_jsonl(raw_path):
        pr_num = pr.get("number")
        if pr_num in seen_pr_numbers:
            continue
        seen_pr_numbers.add(pr_num)
        raw_count += 1

        if header_drop := is_low_signal_pr_header(pr):
            drops[header_drop] += 1
            continue
        if not use_unlinked and not pr.get("closing_issues"):
            drops["no_linked_issue"] += 1
            continue

        task_id = f"{repo.slug}-{pr_num}"
        merge_oid = pr.get("merge_commit") or ""
        base_commit = repo_mgr.resolve_base_commit(
            repo_name=repo.name,
            merge_oid=merge_oid,
            commits_count=int(pr.get("commits_count") or 1),
            expected_changed_files=pr.get("changed_files"),
        )
        if not base_commit:
            drops["missing_commit_in_bare_repo"] += 1
            continue

        filtered_patch, patch_drop = filter_patch(
            parse_unified_diff(repo_mgr.get_diff(repo.name, base_commit, merge_oid)),
            cfg.filters,
            extra_extensions=repo.extra_extensions,
        )
        if patch_drop or filtered_patch is None:
            drops[patch_drop or "patch_filtered"] += 1
            continue

        gt_files: list[str] = []
        gt_spans: list[dict[str, Any]] = []
        sources_by_file: dict[str, tuple[bytes, str]] = {}
        file_lang_counts: Counter[str] = Counter()

        for fd in filtered_patch.target_files:
            fpath = fd.old_path
            src = repo_mgr.read_file_at_commit(repo.name, base_commit, fpath)
            if src is None:
                continue
            flang = detect_language(fpath)
            sources_by_file[fpath] = (src, flang)
            if flang != "unknown":
                file_lang_counts[flang] += 1
            if spans := snapper.snap_file_hunks(fpath, src, fd.base_hunks, language=flang):
                gt_files.append(fpath)
                gt_spans.extend(sp.to_dict() for sp in spans)

        if not gt_files or not gt_spans:
            drops["empty_spans_at_base_commit"] += 1
            continue

        repo_files = repo_mgr.list_files_at_commit(repo.name, base_commit)
        gt_symbols = [str(sp["symbol"]) for sp in gt_spans if sp.get("symbol")]
        sanitized, query_drop = sanitize_pr_query(
            task_id=task_id,
            pr=pr,
            repo_files=repo_files,
            filters=cfg.filters,
            include_unlinked_prs=use_unlinked,
            gt_symbols=gt_symbols,
        )
        if query_drop or sanitized is None:
            drops[query_drop or "query_filtered"] += 1
            continue

        gt_files = sorted(set(gt_files))
        neutral_files = resolve_neutral_files(gt_files, sources_by_file, repo_files)
        dominant_lang = file_lang_counts.most_common(1)[0][0] if file_lang_counts else repo.primary_language

        ds_fh.write(
            json.dumps(
                {
                    "task_id": task_id,
                    "repo": repo.name,
                    "base_commit": base_commit,
                    "language": dominant_lang,
                    "query_type": sanitized.query_type,
                    "changed_lines": filtered_patch.total_target_changed_lines,
                    "query": sanitized.query,
                    "gt_files": gt_files,
                    "gt_spans": gt_spans,
                    "neutral_files": neutral_files,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        audit_fh.write(
            json.dumps(
                {
                    "task_id": task_id,
                    "repo": repo.name,
                    "pr_number": pr_num,
                    "pr_url": pr.get("url") or "",
                    "issue_numbers": sanitized.issue_numbers,
                    "issue_urls": sanitized.issue_urls,
                    "merge_commit": merge_oid,
                    "base_commit": base_commit,
                    "query_type": sanitized.query_type,
                    "paths_scrubbed": sanitized.paths_scrubbed,
                    "symbols_scrubbed": sanitized.symbols_scrubbed,
                    "impl_sections_stripped": sanitized.impl_sections_stripped,
                    "eval_holdout_warning": is_holdout,
                    "changed_lines": filtered_patch.total_target_changed_lines,
                    "gt_file_count": len(gt_files),
                    "gt_span_count": len(gt_spans),
                    "neutral_file_count": len(neutral_files),
                },
                ensure_ascii=False,
            )
            + "\n"
        )

        kept += 1
        qtypes[sanitized.query_type] += 1
        langs[dominant_lang] += 1
        scrubbed += int(sanitized.paths_scrubbed)
        sym_scrubbed += int(sanitized.symbols_scrubbed)
        impl_stripped += int(sanitized.impl_sections_stripped)
        sum_gt_files += len(gt_files)
        sum_gt_spans += len(gt_spans)
        sum_neutral_files += len(neutral_files)

    return {
        "raw_prs": raw_count,
        "kept": kept,
        "query_types": dict(qtypes),
        "languages": dict(langs),
        "drop_reasons": dict(drops.most_common()),
        "paths_scrubbed_count": scrubbed,
        "symbols_scrubbed_count": sym_scrubbed,
        "impl_sections_stripped_count": impl_stripped,
        "sum_gt_files": sum_gt_files,
        "sum_gt_spans": sum_gt_spans,
        "sum_neutral_files": sum_neutral_files,
    }


def _validate_repo_rows(repo: str, indexed_rows: list[tuple[int, dict[str, Any]]], repos_dir: Path) -> list[str]:
    repo_mgr = BareRepoManager(repos_dir)
    errors: list[str] = []
    for idx, row in indexed_rows:
        tid, base_commit = row["task_id"], row["base_commit"]
        if not repo_mgr.commit_exists(repo, base_commit):
            errors.append(f"Line {idx} ({tid}): base_commit {base_commit} missing in {repo}")
            continue

        repo_files = repo_mgr.list_files_at_commit(repo, base_commit)
        gt_set = set(row["gt_files"])
        for gf in row["gt_files"]:
            if gf not in repo_files:
                errors.append(f"Line {idx} ({tid}): gt_file {gf} missing at {base_commit}")
        for nf in row["neutral_files"]:
            if nf not in repo_files:
                errors.append(f"Line {idx} ({tid}): neutral_file {nf} missing at {base_commit}")
            if nf in gt_set:
                errors.append(f"Line {idx} ({tid}): neutral_file {nf} overlaps gt_files")

        line_count_cache: dict[str, int] = {}
        for sp in row["gt_spans"]:
            sf = sp["file"]
            if sf not in line_count_cache:
                content = repo_mgr.read_file_at_commit(repo, base_commit, sf)
                if content is None:
                    errors.append(f"Line {idx} ({tid}): span file {sf} unreadable at {base_commit}")
                    continue
                line_count_cache[sf] = max(1, len(content.splitlines()))
            max_line = line_count_cache[sf]
            if not (1 <= sp["start"] <= sp["end"] <= max_line):
                errors.append(f"Line {idx} ({tid}): invalid span {sf}:{sp['start']}-{sp['end']} (file has {max_line} lines)")
    return errors


def validate_dataset(dataset_path: Path, repos_dir: Path, workers: int = 1) -> dict[str, Any]:
    """Verify every JSONL row against the local bare git repos (files & span line bounds)."""
    required_keys = {"task_id", "repo", "base_commit", "language", "query_type", "query", "gt_files", "gt_spans", "neutral_files"}
    checked = 0
    errors: list[str] = []
    seen_ids: set[str] = set()
    by_repo: dict[str, list[tuple[int, dict[str, Any]]]] = {}

    for idx, row in enumerate(iter_jsonl(dataset_path), start=1):
        checked += 1
        if missing := required_keys - set(row):
            errors.append(f"Line {idx}: missing keys {sorted(missing)}")
            continue
        tid = row["task_id"]
        if tid in seen_ids:
            errors.append(f"Line {idx} ({tid}): duplicate task_id")
        seen_ids.add(tid)
        if not row["query"].strip():
            errors.append(f"Line {idx} ({tid}): empty query")
        by_repo.setdefault(row["repo"], []).append((idx, row))

    for repo_errs in _run_process_pool(_validate_repo_rows, [(r, rows, repos_dir) for r, rows in by_repo.items()], workers):
        errors.extend(repo_errs)

    return {"checked_rows": checked, "error_count": len(errors), "errors": errors[:50], "valid": not errors and checked > 0}

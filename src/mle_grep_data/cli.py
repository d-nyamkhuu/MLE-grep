"""CLI entrypoint for the MLE-grep data collection pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from mle_grep_data.config import load_config, select_repos
from mle_grep_data.github_client import GitHubCLICollector
from mle_grep_data.paraphraser import ParaphraseConfig, paraphrase_dataset
from mle_grep_data.pipeline import build_dataset, validate_dataset
from mle_grep_data.publisher import export_huggingface_bundle
from mle_grep_data.repos import BareRepoManager
from mle_grep_env.utils import configure_logging

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--config", type=Path, default=Path("configs/data/repos.yaml"))
    base.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")

    repo_sel = argparse.ArgumentParser(add_help=False, parents=[base])
    repo_sel.add_argument("--repos", nargs="+", default=None, help="Optional subset of repos")
    repo_sel.add_argument("--strict-holdout", action="store_true", help="Fail on eval_holdout_repos")

    clone_opts = argparse.ArgumentParser(add_help=False)
    clone_opts.add_argument("--protocol", choices=("https", "ssh"), default="https")
    clone_opts.add_argument("--no-update", action="store_true", help="Skip git fetch for existing bare repos")
    clone_opts.add_argument("--depth", type=int, default=None, help="Optional shallow clone depth")

    fetch_opts = argparse.ArgumentParser(add_help=False)
    fetch_opts.add_argument("--max-prs-per-repo", type=int, default=None)
    fetch_opts.add_argument("--linked-only", action="store_true", help="Only include PRs with linked closing issues")
    fetch_opts.add_argument("--linked-ratio", type=float, default=None)
    fetch_opts.add_argument("--reset", action="store_true", help="Discard cached raw PRs and start fresh")

    build_opts = argparse.ArgumentParser(add_help=False)
    build_opts.add_argument("--output-dir", type=Path, default=None)

    parser = argparse.ArgumentParser(
        prog="python -m mle_grep_data.cli",
        description="Clone ML/AI repos as bare clones, collect GitHub Issues/PRs via gh CLI, and build RL localization JSONL datasets.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_clone = sub.add_parser("clone", parents=[repo_sel, clone_opts], help="Clone or update bare git repos")
    p_clone.add_argument("--workers", type=int, default=4)

    sub.add_parser("fetch", parents=[repo_sel, fetch_opts], help="Collect merged PRs & linked issues via gh CLI")

    p_build = sub.add_parser("build", parents=[repo_sel, build_opts], help="Build cleaned JSONL dataset + audit + stats")
    p_build.add_argument("--linked-only", action="store_true")
    p_build.add_argument("--workers", type=int, default=4)

    p_all = sub.add_parser("run-all", parents=[repo_sel, clone_opts, fetch_opts, build_opts], help="Run clone -> fetch -> build -> validate")
    p_all.add_argument("--workers", type=int, default=4)

    p_val = sub.add_parser("validate", parents=[base], help="Validate dataset JSONL against local bare git clones")
    p_val.add_argument("--dataset", type=Path, default=None)
    p_val.add_argument("--workers", type=int, default=8)

    p_para = sub.add_parser("paraphrase", parents=[base], help="Rewrite dataset queries via an OpenAI-compatible LLM")
    p_para.add_argument("--input", type=Path, default=None)
    p_para.add_argument("--output", type=Path, default=None)
    p_para.add_argument("--cache", type=Path, default=None)
    p_para.add_argument("--base-url", default=None, help="Default: $OPENAI_BASE_URL")
    p_para.add_argument("--model", default=ParaphraseConfig.model)
    p_para.add_argument("--api-key", default=None, help="Default: $OPENAI_API_KEY")
    p_para.add_argument("--temperature", type=float, default=ParaphraseConfig.temperature)
    p_para.add_argument("--concurrency", "--workers", dest="concurrency", type=int, default=ParaphraseConfig.concurrency)
    p_para.add_argument("--log-every", type=int, default=ParaphraseConfig.log_every)
    p_para.add_argument("--limit", type=int, default=None)
    p_para.add_argument("--only-query-types", nargs="+", default=None)

    p_hf = sub.add_parser("export-hf", parents=[base], help="Export zero-leakage HF Parquet splits + Dataset Card")
    p_hf.add_argument("--input", type=Path, default=None)
    p_hf.add_argument("--audit", type=Path, default=None)
    p_hf.add_argument("--export-dir", type=Path, default=Path("data/hf_export"))
    p_hf.add_argument("--repo-id", default="nyamkhuu/MLE-grep", help="Dataset repo id shown in the dataset card")
    p_hf.add_argument("--test-repos", nargs="+", default=None, help="Default: test_repos in --config")
    p_hf.add_argument("--val-ratio", type=float, default=0.05)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(verbose=getattr(args, "verbose", False), quiet_http=not getattr(args, "verbose", False))
    cfg = load_config(args.config)

    if args.command == "validate":
        report = validate_dataset(args.dataset or (cfg.paths.processed_dir / "dataset.jsonl"), cfg.paths.repos_dir, workers=args.workers)
        print(json.dumps(report, indent=2))
        return 0 if report["valid"] else 1

    if args.command == "paraphrase":
        pcfg = ParaphraseConfig(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            temperature=args.temperature,
            concurrency=args.concurrency,
            log_every=args.log_every,
        )
        report = paraphrase_dataset(
            input_path=args.input or (cfg.paths.processed_dir / "dataset.jsonl"),
            output_path=args.output or (cfg.paths.processed_dir / "dataset_paraphrased.jsonl"),
            cache_path=args.cache or (cfg.paths.processed_dir / "paraphrase_cache.jsonl"),
            cfg=pcfg,
            limit=args.limit,
            only_query_types=args.only_query_types,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["failed"] == 0 else 1

    if args.command == "export-hf":
        summary = export_huggingface_bundle(
            dataset_path=args.input or (cfg.paths.processed_dir / "dataset_paraphrased.jsonl"),
            audit_path=args.audit or (cfg.paths.processed_dir / "audit.jsonl"),
            raw_dir=cfg.paths.raw_dir,
            export_dir=args.export_dir,
            repo_id=args.repo_id,
            test_repos=args.test_repos or cfg.test_repos,
            val_ratio=args.val_ratio,
        )
        print(json.dumps(summary, indent=2))
        return 0

    repos = select_repos(cfg, requested=args.repos, strict_holdout=args.strict_holdout)

    if args.command in {"clone", "run-all"}:
        repo_mgr = BareRepoManager(cfg.paths.repos_dir)
        workers = max(1, min(getattr(args, "workers", 4), len(repos) or 1))
        failed_clones: list[str] = []

        def _clone_one(rname: str) -> str | None:
            try:
                repo_mgr.ensure_cloned(rname, protocol=args.protocol, update=not args.no_update, depth=args.depth)
                return None
            except Exception as exc:
                logger.error("Clone failed for %s: %s", rname, exc)
                return rname

        if workers == 1:
            failed_clones = [r for repo in repos if (r := _clone_one(repo.name))]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_clone_one, repo.name) for repo in repos]
                failed_clones = [r for fut in as_completed(futs) if (r := fut.result())]
        if failed_clones:
            logger.warning("Clone finished with %d failures: %s", len(failed_clones), failed_clones)

    if args.command in {"fetch", "run-all"}:
        collector = GitHubCLICollector(
            raw_dir=cfg.paths.raw_dir,
            page_size=cfg.fetch.page_size,
            min_rate_limit_remaining=cfg.fetch.min_rate_limit_remaining,
        )
        collector.check_auth()
        max_prs = args.max_prs_per_repo or cfg.fetch.max_prs_per_repo
        linked_ratio = cfg.fetch.linked_pr_ratio if args.linked_ratio is None else args.linked_ratio
        failed_fetches: list[str] = []
        for repo in repos:
            try:
                collector.fetch_repo(repo=repo, max_prs=max_prs, linked_only=args.linked_only, linked_ratio=linked_ratio, reset=args.reset)
            except Exception as exc:
                logger.error("Fetch failed for %s: %s", repo.name, exc)
                failed_fetches.append(repo.name)
        if failed_fetches:
            logger.warning("Fetch finished with %d failures: %s", len(failed_fetches), failed_fetches)

    if args.command in {"build", "run-all"}:
        include_unlinked = False if args.linked_only else cfg.fetch.include_unlinked_prs
        summary = build_dataset(
            cfg=cfg, repos=repos, output_dir=args.output_dir, include_unlinked_prs=include_unlinked, workers=getattr(args, "workers", 4)
        )
        print(json.dumps(summary, indent=2))
        if args.command == "run-all":
            val_report = validate_dataset((args.output_dir or cfg.paths.processed_dir) / "dataset.jsonl", cfg.paths.repos_dir, workers=getattr(args, "workers", 8))
            print("\nValidation report:\n" + json.dumps(val_report, indent=2))
            if not val_report["valid"]:
                return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

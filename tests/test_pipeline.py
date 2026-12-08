"""End-to-end pipeline test against a real temporary bare git repository."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from mle_grep_data.config import (
    DEFAULT_HOLDOUT_REPOS,
    FetchConfig,
    FilterConfig,
    PathsConfig,
    PipelineConfig,
    RepoConfig,
    validate_holdouts,
)
from mle_grep_data.pipeline import build_dataset, validate_dataset


def _git(args: list[str], cwd: Path) -> str:
    proc = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def _create_sample_bare_repo(tmp_path: Path) -> tuple[Path, str, str]:
    work = tmp_path / "work"
    work.mkdir()
    _git(["init"], work)
    _git(["config", "user.email", "test@example.com"], work)
    _git(["config", "user.name", "Test User"], work)

    (work / "pkg").mkdir()
    (work / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (work / "pkg" / "helper.py").write_text("def clamp(x, hi):\n    return min(x, hi)\n", encoding="utf-8")
    (work / "pkg" / "engine.py").write_text(
        "from pkg.helper import clamp\n\n"
        "class Engine:\n"
        "    def step(self, tokens: int, cap: int) -> int:\n"
        "        value = clamp(tokens, cap)\n"
        "        return value\n",
        encoding="utf-8",
    )
    _git(["add", "."], work)
    _git(["commit", "-m", "initial commit"], work)
    base_oid = _git(["rev-parse", "HEAD"], work)

    # Apply a squash-like PR commit modifying Engine.step (+10 lines)
    (work / "pkg" / "engine.py").write_text(
        "from pkg.helper import clamp\n\n"
        "class Engine:\n"
        "    def step(self, tokens: int, cap: int) -> int:\n"
        "        if tokens < 0:\n"
        "            raise ValueError('tokens must be non-negative')\n"
        "        if cap <= 0:\n"
        "            raise ValueError('cap must be positive')\n"
        "        value = clamp(tokens, cap)\n"
        "        adjusted = value + 0\n"
        "        # keep budget non-negative\n"
        "        if adjusted < 0:\n"
        "            adjusted = 0\n"
        "        return adjusted\n",
        encoding="utf-8",
    )
    (work / "tests").mkdir()
    (work / "tests" / "test_engine.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    _git(["add", "."], work)
    _git(["commit", "-m", "Fix negative token validation (#42)"], work)
    merge_oid = _git(["rev-parse", "HEAD"], work)

    repos_dir = tmp_path / "repos"
    repos_dir.mkdir()
    bare_path = repos_dir / "org__demo.git"
    _git(["clone", "--bare", str(work), str(bare_path)], tmp_path)
    return repos_dir, base_oid, merge_oid


def test_end_to_end_build_and_validate(tmp_path: Path):
    repos_dir, base_oid, merge_oid = _create_sample_bare_repo(tmp_path)
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()

    raw_pr = {
        "repo": "org/demo",
        "number": 42,
        "title": "Validate negative token counts in engine step",
        "body": "Adds input validation for negative token counts and non-positive caps during execution.",
        "url": "https://github.com/org/demo/pull/42",
        "base_ref_oid": base_oid,
        "merge_commit": merge_oid,
        "commits_count": 1,
        "changed_files": 2,
        "author": "alice",
        "labels": ["bug"],
        "closing_issues": [
            {
                "number": 17,
                "title": "Engine step silently accepts negative token budget",
                "body": "When passing negative token counts to Engine.step, invalid budgets propagate instead of raising ValueError.",
                "url": "https://github.com/org/demo/issues/17",
                "author": "bob",
            }
        ],
    }
    (raw_dir / "org__demo_prs.jsonl").write_text(json.dumps(raw_pr) + "\n", encoding="utf-8")

    cfg = PipelineConfig(
        paths=PathsConfig(repos_dir=repos_dir, raw_dir=raw_dir, processed_dir=processed_dir),
        fetch=FetchConfig(include_unlinked_prs=True),
        filters=FilterConfig(min_changed_lines=5, min_query_chars=30, scrub_path_ratio=0.0),
        repos=[RepoConfig(name="org/demo", primary_language="python")],
    )

    summary = build_dataset(cfg, cfg.repos)
    assert summary["total_raw_prs"] == 1
    assert summary["total_kept"] == 1
    assert summary["query_types"] == {"real_issue_pr": 1}

    ds_path = processed_dir / "dataset.jsonl"
    rows = [json.loads(line) for line in ds_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    row = rows[0]
    assert row["task_id"] == "org__demo-42"
    assert row["base_commit"] == base_oid
    assert row["gt_files"] == ["pkg/engine.py"]
    assert row["neutral_files"] == ["pkg/helper.py"]
    assert row["changed_lines"] >= 5
    assert len(row["gt_spans"]) == 1
    assert row["gt_spans"][0]["symbol"].endswith("step")

    val_report = validate_dataset(ds_path, repos_dir)
    assert val_report["valid"] is True
    assert val_report["checked_rows"] == 1
    assert val_report["error_count"] == 0


def test_holdout_policy_strict_vs_warn():
    sk = [RepoConfig(name="scikit-learn/scikit-learn")]
    assert len(validate_holdouts(sk, DEFAULT_HOLDOUT_REPOS, policy="warn")) == 1
    with pytest.raises(ValueError):
        validate_holdouts(sk, DEFAULT_HOLDOUT_REPOS, policy="strict")

"""Tests for query construction, bot/noise filtering, and 80/20 path scrubbing."""

from mle_grep_data.config import FilterConfig
from mle_grep_data.sanitizer import sanitize_pr_query, should_scrub_task


def test_rejects_bots_and_reverts():
    cfg = FilterConfig()
    res, drop = sanitize_pr_query(
        "repo-1",
        {"author": "dependabot[bot]", "title": "Bump foo", "body": "a" * 100, "closing_issues": []},
        frozenset(),
        cfg,
    )
    assert res is None and drop == "bot_author"

    res, drop = sanitize_pr_query(
        "repo-2",
        {"author": "alice", "title": 'Revert "Add paged attention"', "body": "a" * 100, "closing_issues": []},
        frozenset(),
        cfg,
    )
    assert res is None and drop == "low_signal_title"


def test_issue_linked_and_unlinked_pr_scrubbing():
    repo_files = frozenset({"vllm/engine/llm_engine.py", "vllm/core/scheduler.py"})
    cfg_scrub = FilterConfig(scrub_path_ratio=1.0, min_query_chars=30)
    cfg_keep = FilterConfig(scrub_path_ratio=0.0, min_query_chars=30)

    pr_with_issue = {
        "author": "dev1",
        "title": "Fix scheduler crash",
        "body": "PR description",
        "closing_issues": [
            {
                "number": 101,
                "url": "https://github.com/vllm-project/vllm/issues/101",
                "author": "user1",
                "title": "Crash during preempted request scheduling",
                "body": (
                    "### Your current environment\npip list dump here\n\n"
                    "### Describe the bug\n"
                    'Traceback (most recent call last):\n'
                    '  File "vllm/core/scheduler.py", line 214, in schedule\n'
                    "ValueError: Negative token budget in vllm/engine/llm_engine.py\n"
                ),
            }
        ],
    }

    scrubbed, drop = sanitize_pr_query("vllm-1", pr_with_issue, repo_files, cfg_scrub)
    assert drop is None and scrubbed is not None
    assert scrubbed.query_type == "real_issue_pr"
    assert scrubbed.paths_scrubbed is True
    assert "vllm/core/scheduler.py" not in scrubbed.query
    assert "vllm/engine/llm_engine.py" not in scrubbed.query
    assert "pip list dump" not in scrubbed.query
    assert "ValueError: Negative token budget" in scrubbed.query

    kept, drop = sanitize_pr_query("vllm-1", pr_with_issue, repo_files, cfg_keep)
    assert drop is None and kept is not None
    assert kept.paths_scrubbed is False
    assert "vllm/core/scheduler.py" in kept.query

    # Unlinked PR (feature / change request)
    unlinked_pr = {
        "author": "dev2",
        "title": "Support FP8 KV cache scaling per attention head",
        "body": (
            "Adds per-head FP8 KV cache quantization scaling factors to reduce accuracy degradation.\n"
            "Modified vllm/engine/llm_engine.py for wiring.\n\n"
            "## Test Plan\n- [x] Added unit tests\n\nFixes #999\n"
        ),
        "closing_issues": [],
    }
    res_pr, drop = sanitize_pr_query("vllm-2", unlinked_pr, repo_files, cfg_scrub, include_unlinked_prs=True)
    assert drop is None and res_pr is not None
    assert res_pr.query_type == "real_pr"
    assert "Test Plan" not in res_pr.query
    assert "vllm/engine/llm_engine.py" not in res_pr.query
    assert "FP8 KV cache quantization scaling" in res_pr.query


def test_deterministic_scrub_ratio():
    scrubbed = sum(should_scrub_task(f"task-{i}", ratio=0.8, seed=42) for i in range(1000))
    assert 750 <= scrubbed <= 850


def test_pr_impl_section_stripping_and_symbol_scrubbing():
    cfg_scrub = FilterConfig(scrub_path_ratio=1.0, min_query_chars=40)
    pr_with_claims = {
        "author": "dev1",
        "title": "[Bugfix] Match ignored unexpected keys after renaming",
        "body": (
            "## Overview\n\n"
            "The Transformers backend matched ignored unexpected keys against raw checkpoint names "
            "instead of renamed keys, causing patterns written for renamed keys to fail.\n\n"
            "## Claims\n\n"
            "- `Base._drop_ignored_unexpected` now matches after Transformers renamings.\n"
            "- `_drop_ignored_unexpected` drops unused norms.\n"
        ),
        "closing_issues": [],
    }
    res, drop = sanitize_pr_query(
        "vllm-69918",
        pr_with_claims,
        frozenset(),
        cfg_scrub,
        include_unlinked_prs=True,
        gt_symbols=["Base._drop_ignored_unexpected"],
    )
    assert drop is None and res is not None
    assert res.impl_sections_stripped is True
    assert "## Claims" not in res.query
    assert "_drop_ignored_unexpected" not in res.query
    assert "raw checkpoint names" in res.query

    # If a PR ONLY has a Changes section, keep its prose but scrub GT symbols
    pr_only_changes = {
        "author": "dev2",
        "title": "Fix KV cache scaling",
        "body": (
            "## Changes\n\n"
            "Updated `MultimodalModelInfo::from_loaded` and `MultimodalModelInfo` to resolve "
            "per-modality item caps consistently at model load time.\n"
        ),
        "closing_issues": [],
    }
    res2, drop2 = sanitize_pr_query(
        "vllm-69864",
        pr_only_changes,
        frozenset(),
        cfg_scrub,
        include_unlinked_prs=True,
        gt_symbols=["MultimodalModelInfo::from_loaded"],
    )
    assert drop2 is None and res2 is not None
    assert res2.impl_sections_stripped is False
    assert res2.symbols_scrubbed is True
    assert "MultimodalModelInfo::from_loaded" not in res2.query
    assert "`MultimodalModelInfo`" not in res2.query
    assert "per-modality item caps" in res2.query

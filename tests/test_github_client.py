"""Tests for balanced two-pass GitHub CLI GraphQL collector."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mle_grep_data.config import RepoConfig
from mle_grep_data.github_client import GitHubCLICollector, build_linked_search_query


def _make_pr_node(num: int, linked: bool) -> dict[str, Any]:
    issues = (
        [
            {
                "number": num + 1000,
                "title": f"Issue for {num}",
                "body": "Repro steps here",
                "url": f"https://github.com/org/repo/issues/{num + 1000}",
                "state": "CLOSED",
                "createdAt": "2026-10-01T00:00:00Z",
                "author": {"login": "reporter"},
                "labels": {"nodes": []},
            }
        ]
        if linked
        else []
    )
    return {
        "number": num,
        "title": f"PR {num}",
        "body": "Body text",
        "url": f"https://github.com/org/repo/pull/{num}",
        "createdAt": "2026-10-02T00:00:00Z",
        "mergedAt": "2026-10-03T00:00:00Z",
        "baseRefName": "main",
        "baseRefOid": "aaa",
        "headRefOid": "bbb",
        "changedFiles": 2,
        "additions": 20,
        "deletions": 5,
        "author": {"login": "dev"},
        "mergeCommit": {"oid": f"oid{num}"},
        "commits": {"totalCount": 1},
        "labels": {"nodes": []},
        "closingIssuesReferences": {"nodes": issues},
    }


def test_build_linked_search_query():
    q1 = build_linked_search_query("vllm-project/vllm")
    assert q1 == "repo:vllm-project/vllm is:pr is:merged linked:issue sort:created-desc"
    q2 = build_linked_search_query("vllm-project/vllm", before_date="2026-09-15")
    assert "created:<=2026-09-15" in q2


def test_balanced_two_pass_fetch_deduplicates(tmp_path: Path, monkeypatch):
    collector = GitHubCLICollector(raw_dir=tmp_path, page_size=10)
    calls: list[str] = []

    def fake_query(query: str, string_vars: dict[str, str], int_vars: dict[str, int], label: str) -> dict[str, Any]:
        calls.append(label)
        if "linked-search" in label:
            return {
                "data": {
                    "search": {
                        "issueCount": 3,
                        "pageInfo": {"hasNextPage": False, "endCursor": "c_linked"},
                        "nodes": [_make_pr_node(10, linked=True), _make_pr_node(11, linked=True)],
                    },
                    "rateLimit": {"remaining": 4999, "resetAt": "2026-11-25T20:00:00Z", "cost": 1},
                }
            }
        return {
            "data": {
                "repository": {
                    "pullRequests": {
                        "pageInfo": {"hasNextPage": False, "endCursor": "c_gen"},
                        "nodes": [
                            _make_pr_node(10, linked=True),  # duplicate of Pass A
                            _make_pr_node(20, linked=False),
                            _make_pr_node(21, linked=False),
                        ],
                    }
                },
                "rateLimit": {"remaining": 4998, "resetAt": "2026-11-25T20:00:00Z", "cost": 1},
            }
        }

    monkeypatch.setattr(collector, "_query_graphql", fake_query)
    repo = RepoConfig(name="org/repo")
    out_path = collector.fetch_repo(repo, max_prs=4, linked_ratio=0.5)

    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert [r["number"] for r in rows] == [10, 11, 20, 21]
    assert sum(1 for r in rows if r["closing_issues"]) == 2
    assert len(calls) == 2

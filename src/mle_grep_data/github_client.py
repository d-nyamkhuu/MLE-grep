"""GitHub CLI (`gh api graphql`) collector for merged PRs and linked Issues."""

from __future__ import annotations

import json
import logging
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from mle_grep_data.config import RepoConfig
from mle_grep_env.utils import atomic_write_text, iter_jsonl

logger = logging.getLogger(__name__)

PR_FIELDS_FRAGMENT = """
number title body url createdAt mergedAt baseRefName baseRefOid headRefOid
changedFiles additions deletions
author { login }
mergeCommit { oid }
commits { totalCount }
labels(first: 20) { nodes { name } }
closingIssuesReferences(first: 5) {
  nodes {
    number title body url state createdAt
    author { login }
    labels(first: 10) { nodes { name } }
  }
}
"""

MERGED_PRS_GRAPHQL_QUERY = f"""
query($owner: String!, $name: String!, $pageSize: Int!, $cursor: String) {{
  repository(owner: $owner, name: $name) {{
    pullRequests(states: MERGED, orderBy: {{field: CREATED_AT, direction: DESC}}, first: $pageSize, after: $cursor) {{
      pageInfo {{ hasNextPage endCursor }}
      nodes {{ {PR_FIELDS_FRAGMENT} }}
    }}
  }}
  rateLimit {{ remaining resetAt cost }}
}}
"""

LINKED_PRS_SEARCH_GRAPHQL_QUERY = f"""
query($searchQuery: String!, $pageSize: Int!, $cursor: String) {{
  search(query: $searchQuery, type: ISSUE, first: $pageSize, after: $cursor) {{
    issueCount
    pageInfo {{ hasNextPage endCursor }}
    nodes {{ ... on PullRequest {{ {PR_FIELDS_FRAGMENT} }} }}
  }}
  rateLimit {{ remaining resetAt cost }}
}}
"""


class GitHubCLIError(RuntimeError):
    """Raised when `gh` fails or is unauthenticated."""


class GitHubCLICollector:
    """Fetches merged PRs and linked issues via `gh api graphql` with two-pass resume support."""

    def __init__(self, raw_dir: Path, page_size: int = 50, min_rate_limit_remaining: int = 100) -> None:
        self.raw_dir = raw_dir
        self.page_size = min(max(page_size, 1), 100)
        self.min_rate_limit_remaining = min_rate_limit_remaining

    @staticmethod
    def check_auth() -> None:
        proc = subprocess.run(["gh", "auth", "status"], capture_output=True, text=True)
        if proc.returncode != 0:
            raise GitHubCLIError(f"GitHub CLI is not authenticated. Run `gh auth login` first.\n{proc.stderr.strip()}")

    def raw_prs_path(self, repo: RepoConfig) -> Path:
        return self.raw_dir / f"{repo.slug}_prs.jsonl"

    def state_path(self, repo: RepoConfig) -> Path:
        return self.raw_dir / f"{repo.slug}_state.json"

    def fetch_repo(
        self,
        repo: RepoConfig,
        max_prs: int = 500,
        linked_only: bool = False,
        linked_ratio: float = 0.5,
        reset: bool = False,
    ) -> Path:
        """Fetch merged PRs for a repo into a resumable JSONL cache."""
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.raw_prs_path(repo)
        st_path = self.state_path(repo)
        if reset:
            out_path.unlink(missing_ok=True)
            st_path.unlink(missing_ok=True)

        effective_ratio = 1.0 if linked_only else max(0.0, min(1.0, linked_ratio))
        linked_target = int(round(max_prs * effective_ratio))
        seen_numbers, total_count, linked_count = self._load_cached_counts(out_path)
        state = self._load_state(st_path)

        if linked_target > 0 and linked_count < linked_target and not state["linked"]["exhausted"]:
            logger.info("%s: Pass A (linked-issue search) cached_linked=%d target_linked=%d", repo.name, linked_count, linked_target)
            total_count, linked_count = self._fetch_linked_pass(
                repo, out_path, st_path, state, seen_numbers, total_count, linked_count, linked_target
            )

        if not linked_only and total_count < max_prs and not state["general"]["exhausted"]:
            logger.info("%s: Pass B (merged PR stream) cached_total=%d target_total=%d", repo.name, total_count, max_prs)
            total_count, linked_count = self._fetch_general_pass(
                repo, out_path, st_path, state, seen_numbers, total_count, linked_count, max_prs
            )
        elif total_count >= max_prs and linked_count >= linked_target:
            logger.info("%s: cache already satisfies targets (total=%d/%d, linked=%d/%d); skipping.", repo.name, total_count, max_prs, linked_count, linked_target)

        return out_path

    def _fetch_linked_pass(
        self,
        repo: RepoConfig,
        out_path: Path,
        st_path: Path,
        state: dict[str, Any],
        seen_numbers: set[int],
        total_count: int,
        linked_count: int,
        linked_target: int,
    ) -> tuple[int, int]:
        lstate = state["linked"]
        cursor: str | None = lstate.get("cursor")
        before_date: str | None = lstate.get("before_date")
        window_fetched = int(lstate.get("window_fetched", 0))
        pages_scanned = int(lstate.get("pages_scanned", 0))
        oldest_created: str | None = lstate.get("oldest_created_in_window")

        with out_path.open("a", encoding="utf-8") as fh:
            while linked_count < linked_target:
                q = build_linked_search_query(repo.name, before_date=before_date)
                payload = self._query_graphql(
                    LINKED_PRS_SEARCH_GRAPHQL_QUERY,
                    string_vars={"searchQuery": q, **({"cursor": cursor} if cursor else {})},
                    int_vars={"pageSize": self.page_size},
                    label=f"{repo.name} [linked-search]",
                )
                search_conn = (payload.get("data") or {}).get("search") or {}
                nodes = search_conn.get("nodes") or []
                page_info = search_conn.get("pageInfo") or {}
                issue_count = int(search_conn.get("issueCount") or 0)
                pages_scanned += 1
                window_fetched += len(nodes)

                for node in nodes:
                    if not node or "number" not in node:
                        continue
                    created_at = node.get("createdAt") or ""
                    if created_at and (oldest_created is None or created_at < oldest_created):
                        oldest_created = created_at
                    record = normalize_pr_node(repo.name, node)
                    if record["number"] in seen_numbers or not record["closing_issues"]:
                        continue
                    seen_numbers.add(record["number"])
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    total_count += 1
                    linked_count += 1
                    if linked_count >= linked_target:
                        break

                fh.flush()
                exhausted = False
                if page_info.get("hasNextPage") and window_fetched < 950:
                    cursor = page_info.get("endCursor")
                elif issue_count >= 950 and oldest_created:
                    next_before = _previous_iso_date(oldest_created)
                    if next_before and next_before != before_date:
                        before_date, cursor, window_fetched, oldest_created = next_before, None, 0, None
                    else:
                        exhausted = True
                else:
                    exhausted = True

                lstate.update(
                    cursor=cursor,
                    before_date=before_date,
                    window_fetched=window_fetched,
                    oldest_created_in_window=oldest_created,
                    pages_scanned=pages_scanned,
                    exhausted=exhausted,
                )
                state.update(total_cached=total_count, linked_cached=linked_count)
                self._save_state(st_path, state)

                rate = (payload.get("data") or {}).get("rateLimit") or {}
                logger.info(
                    "%s [linked]: page %d done -> linked=%d/%d total=%d (rate_limit remaining=%s)",
                    repo.name, pages_scanned, linked_count, linked_target, total_count, rate.get("remaining"),
                )
                if exhausted or linked_count >= linked_target:
                    break
                self._handle_rate_limit(rate)

        return total_count, linked_count

    def _fetch_general_pass(
        self,
        repo: RepoConfig,
        out_path: Path,
        st_path: Path,
        state: dict[str, Any],
        seen_numbers: set[int],
        total_count: int,
        linked_count: int,
        max_prs: int,
    ) -> tuple[int, int]:
        gstate = state["general"]
        cursor: str | None = gstate.get("cursor")
        pages_scanned = int(gstate.get("pages_scanned", 0))

        with out_path.open("a", encoding="utf-8") as fh:
            while total_count < max_prs:
                payload = self._query_graphql(
                    MERGED_PRS_GRAPHQL_QUERY,
                    string_vars={"owner": repo.owner, "name": repo.repo, **({"cursor": cursor} if cursor else {})},
                    int_vars={"pageSize": self.page_size},
                    label=f"{repo.name} [general]",
                )
                repo_data = (payload.get("data") or {}).get("repository")
                if not repo_data:
                    raise GitHubCLIError(f"Repository {repo.name} not found or inaccessible via gh CLI.")

                pr_conn = repo_data["pullRequests"]
                page_info = pr_conn.get("pageInfo") or {}
                pages_scanned += 1

                for node in pr_conn.get("nodes") or []:
                    if not node:
                        continue
                    record = normalize_pr_node(repo.name, node)
                    if record["number"] in seen_numbers:
                        continue
                    seen_numbers.add(record["number"])
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    total_count += 1
                    linked_count += int(bool(record["closing_issues"]))
                    if total_count >= max_prs:
                        break

                fh.flush()
                cursor = page_info.get("endCursor")
                exhausted = not bool(page_info.get("hasNextPage"))
                gstate.update(cursor=cursor, pages_scanned=pages_scanned, exhausted=exhausted)
                state.update(total_cached=total_count, linked_cached=linked_count)
                self._save_state(st_path, state)

                rate = (payload.get("data") or {}).get("rateLimit") or {}
                logger.info(
                    "%s [general]: page %d done -> total=%d/%d linked=%d (rate_limit remaining=%s)",
                    repo.name, pages_scanned, total_count, max_prs, linked_count, rate.get("remaining"),
                )
                if exhausted or total_count >= max_prs:
                    break
                self._handle_rate_limit(rate)

        return total_count, linked_count

    def _query_graphql(
        self, query: str, string_vars: dict[str, str], int_vars: dict[str, int], label: str
    ) -> dict[str, Any]:
        cmd = ["gh", "api", "graphql", "-f", f"query={query}"]
        for k, v in string_vars.items():
            cmd.extend(["-f", f"{k}={v}"])
        for k, v in int_vars.items():
            cmd.extend(["-F", f"{k}={v}"])

        max_attempts = 4
        for attempt in range(1, max_attempts + 1):
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0:
                data = json.loads(proc.stdout)
                if not data.get("errors"):
                    return data
                err_msg = json.dumps(data["errors"])
                if attempt < max_attempts and ("RATE_LIMITED" in err_msg or "Something went wrong" in err_msg):
                    sleep_s = 2**attempt * 3
                    logger.warning("GraphQL transient error for %s (%d/%d): %s; retrying in %ds", label, attempt, max_attempts, err_msg, sleep_s)
                    time.sleep(sleep_s)
                    continue
                raise GitHubCLIError(f"GraphQL errors for {label}: {err_msg}")

            stderr = proc.stderr.strip()
            if attempt < max_attempts:
                sleep_s = 2**attempt * 3
                logger.warning("gh api graphql failed for %s (%d/%d): %s; retrying in %ds", label, attempt, max_attempts, stderr, sleep_s)
                time.sleep(sleep_s)
            else:
                raise GitHubCLIError(f"gh api graphql failed for {label} after {max_attempts} attempts: {stderr}")
        raise GitHubCLIError("Unreachable GraphQL retry state")

    def _handle_rate_limit(self, rate: dict[str, Any]) -> None:
        remaining, reset_at = rate.get("remaining"), rate.get("resetAt")
        if remaining is None or remaining >= self.min_rate_limit_remaining:
            return
        sleep_seconds = 60
        if isinstance(reset_at, str):
            try:
                delta = (datetime.fromisoformat(reset_at) - datetime.now(UTC)).total_seconds()
                sleep_seconds = max(5, int(delta) + 5)
            except ValueError:
                pass
        logger.warning("GitHub GraphQL rate limit low (%s remaining). Sleeping %ds until reset.", remaining, sleep_seconds)
        time.sleep(sleep_seconds)

    @staticmethod
    def _load_cached_counts(out_path: Path) -> tuple[set[int], int, int]:
        seen: set[int] = set()
        total = linked = 0
        for rec in iter_jsonl(out_path, skip_invalid=True):
            num = rec.get("number")
            if isinstance(num, int) and num not in seen:
                seen.add(num)
                total += 1
                linked += int(bool(rec.get("closing_issues")))
        return seen, total, linked

    @staticmethod
    def _load_state(st_path: Path) -> dict[str, Any]:
        default_state: dict[str, Any] = {
            "linked": {"cursor": None, "before_date": None, "window_fetched": 0, "oldest_created_in_window": None, "pages_scanned": 0, "exhausted": False},
            "general": {"cursor": None, "pages_scanned": 0, "exhausted": False},
        }
        if not st_path.exists():
            return default_state
        try:
            raw = json.loads(st_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("Corrupt/unreadable state file %s; resetting pagination state.", st_path)
            return default_state
        for key in ("linked", "general"):
            if isinstance(raw.get(key), dict):
                default_state[key].update(raw[key])
        return default_state

    @staticmethod
    def _save_state(st_path: Path, state: dict[str, Any]) -> None:
        payload = {**state, "updated_at": datetime.now(UTC).isoformat()}
        atomic_write_text(st_path, json.dumps(payload, indent=2))


def build_linked_search_query(repo_name: str, before_date: str | None = None) -> str:
    parts = [f"repo:{repo_name}", "is:pr", "is:merged", "linked:issue", "sort:created-desc"]
    if before_date:
        parts.append(f"created:<={before_date}")
    return " ".join(parts)


def _previous_iso_date(iso_timestamp: str) -> str | None:
    try:
        return (datetime.fromisoformat(iso_timestamp) - timedelta(days=1)).strftime("%Y-%m-%d")
    except ValueError:
        return None


def normalize_pr_node(repo_name: str, node: dict[str, Any]) -> dict[str, Any]:
    """Flatten a GraphQL PullRequest node into a clean serializable dictionary."""
    closing_issues = [
        {
            "number": iss.get("number"),
            "title": iss.get("title") or "",
            "body": iss.get("body") or "",
            "url": iss.get("url") or "",
            "state": iss.get("state") or "",
            "created_at": iss.get("createdAt") or "",
            "author": (iss.get("author") or {}).get("login") or "",
            "labels": [lb["name"] for lb in ((iss.get("labels") or {}).get("nodes") or []) if lb and lb.get("name")],
        }
        for iss in ((node.get("closingIssuesReferences") or {}).get("nodes") or [])
        if iss
    ]
    return {
        "repo": repo_name,
        "number": int(node["number"]),
        "title": node.get("title") or "",
        "body": node.get("body") or "",
        "url": node.get("url") or "",
        "created_at": node.get("createdAt") or "",
        "merged_at": node.get("mergedAt") or "",
        "base_ref_name": node.get("baseRefName") or "",
        "base_ref_oid": node.get("baseRefOid") or "",
        "head_ref_oid": node.get("headRefOid") or "",
        "merge_commit": (node.get("mergeCommit") or {}).get("oid") or "",
        "commits_count": int((node.get("commits") or {}).get("totalCount") or 1),
        "changed_files": int(node.get("changedFiles") or 0),
        "additions": int(node.get("additions") or 0),
        "deletions": int(node.get("deletions") or 0),
        "author": (node.get("author") or {}).get("login") or "",
        "labels": [lb["name"] for lb in ((node.get("labels") or {}).get("nodes") or []) if lb and lb.get("name")],
        "closing_issues": closing_issues,
    }

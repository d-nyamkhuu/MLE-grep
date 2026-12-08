"""Query construction, bot/noise filtering, and deterministic 80/20 path & symbol scrubbing."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from mle_grep_data.config import FilterConfig

KNOWN_BOT_AUTHORS = frozenset(
    {
        "dependabot", "dependabot-preview", "renovate", "pre-commit-ci", "github-actions",
        "mergify", "copybara-service", "pytorchmergebot", "pytorchbot", "facebook-github-bot",
        "huggingface-bot", "vllm-bot", "codecov", "allcontributors",
    }
)

LOW_SIGNAL_TITLE_RE = re.compile(
    r"^\s*(?:revert\s+\"|\[?backport\b|bump\s+|chore\(deps\)|release\s+v?\d|merge\s+branch\b|merge\s+pull\s+request\b)",
    re.IGNORECASE,
)

HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
DETAILS_ENV_RE = re.compile(
    r"<details[^>]*>.*?(?:environment|system\s+info|pip\s+list|nvidia-smi|collect_env|installed\s+packages).*?</details>",
    re.IGNORECASE | re.DOTALL,
)
MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")

PR_ALWAYS_STRIP_SECTION_RE = re.compile(
    r"(?im)^#{1,4}\s*(?:test\s*plan|testing|how\s+was\s+this\s+tested|test\s+results?|checklist|"
    r"before\s+submitting|code\s+review|pr\s+checklist|files?\s+changed|diff\s+summary|"
    r"essential\s+elements)\b.*?(?=^#{1,4}\s|\Z)",
    re.DOTALL,
)
PR_IMPL_LEAK_SECTION_RE = re.compile(
    r"(?im)^#{1,4}\s*(?:claims|changes|summary\s+of\s+changes|key\s+changes|what\s+changed|"
    r"code\s+changes|implementation(?:\s+details)?|technical\s+details|proposed\s+changes|"
    r"solution|modifications)\b.*?(?=^#{1,4}\s|\Z)",
    re.DOTALL,
)
ISSUE_ENV_SECTION_RE = re.compile(
    r"(?im)^#{1,4}\s*(?:your\s+current\s+environment|environment|system\s+info(?:rmation)?|"
    r"version\s+info|system\s+details)\b.*?(?=^#{1,4}\s|\Z)",
    re.DOTALL,
)
PR_LINK_FOOTER_RE = re.compile(
    r"(?im)^\s*(?:fixes|closes|resolves|fix|close|resolve|co-authored-by|signed-off-by)\s*:?\s*(?:#\d+|https?://\S+|.+<[^>]+>).*$"
)
CHECKBOX_LINE_RE = re.compile(r"(?m)^\s*-\s*\[[ xX]\]\s+.*$")
BEFORE_SUBMIT_BANNER_RE = re.compile(r"(?im)^\*{0,2}\s*before\s+submitting,?\s+please\s+read.*$")

PY_TRACEBACK_FILE_RE = re.compile(r'File\s+"([^"]+)",\s+line\s+\d+(?:,\s+in\s+[A-Za-z0-9_<>]+)?')
STACK_FRAME_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.(?:py|pyi|pyx|c|h|cc|cpp|cxx|hpp|cu|cuh|go|rs|ts|tsx|js|jsx)(?::\d+(?::\d+)?)?"
)
GH_BLOB_URL_RE = re.compile(r"https?://github\.com/[^/\s]+/[^/\s]+/(?:blob|tree)/[^\s)]+")

GENERIC_SYMBOLS = frozenset(
    {
        "init", "__init__", "__call__", "__repr__", "__str__", "main", "step", "forward",
        "run", "apply", "call", "load", "save", "parse", "build", "create", "update",
        "delete", "reset", "close", "start", "stop", "check", "validate", "config",
        "utils", "model", "engine", "client", "server", "helper",
    }
)


@dataclass
class SanitizedQuery:
    query: str
    query_type: str  # "real_issue_pr" | "real_pr"
    paths_scrubbed: bool
    symbols_scrubbed: bool
    impl_sections_stripped: bool
    issue_numbers: list[int]
    issue_urls: list[str]


def is_bot_author(author: str) -> bool:
    if not author:
        return False
    low = author.lower()
    return low.endswith(("[bot]", "-bot")) or low in KNOWN_BOT_AUTHORS


def is_low_signal_pr_header(pr: dict[str, Any]) -> str | None:
    """Fast pre-check before reading git blobs / AST parsing."""
    if is_bot_author(pr.get("author") or ""):
        return "bot_author"
    if LOW_SIGNAL_TITLE_RE.match((pr.get("title") or "").strip()):
        return "low_signal_title"
    return None


def should_scrub_task(task_id: str, ratio: float, seed: int) -> bool:
    if ratio <= 0.0:
        return False
    if ratio >= 1.0:
        return True
    digest = hashlib.sha256(f"{seed}:{task_id}".encode()).digest()
    return (int.from_bytes(digest[:4], "big") / float(2**32)) < ratio


def sanitize_pr_query(
    task_id: str,
    pr: dict[str, Any],
    repo_files: frozenset[str],
    filters: FilterConfig,
    include_unlinked_prs: bool = True,
    gt_symbols: Sequence[str] | None = None,
) -> tuple[SanitizedQuery | None, str | None]:
    """Construct, filter, and optionally de-leak the search query for a PR."""
    if header_drop := is_low_signal_pr_header(pr):
        return None, header_drop

    pr_title = (pr.get("title") or "").strip()
    closing_issues = [
        iss for iss in (pr.get("closing_issues") or []) if iss and not is_bot_author(iss.get("author") or "")
    ]

    impl_sections_stripped = False
    if closing_issues:
        query_type = "real_issue_pr"
        raw_text = _build_issue_query(closing_issues[:2])
        issue_numbers = [int(i["number"]) for i in closing_issues[:2] if i.get("number") is not None]
        issue_urls = [str(i.get("url") or "") for i in closing_issues[:2] if i.get("url")]
    elif include_unlinked_prs:
        query_type = "real_pr"
        raw_text, impl_sections_stripped = _build_pr_query(pr_title, pr.get("body") or "", min_query_chars=filters.min_query_chars)
        issue_numbers, issue_urls = [], []
    else:
        return None, "no_linked_issue"

    cleaned = _normalize_whitespace(raw_text)
    if len(cleaned) < filters.min_query_chars:
        return None, "query_too_short"

    scrub = should_scrub_task(task_id, filters.scrub_path_ratio, filters.scrub_seed)
    symbols_scrubbed = False
    if scrub:
        cleaned = scrub_paths_and_tracebacks(cleaned, repo_files)
        if query_type == "real_pr" and gt_symbols:
            cleaned, symbols_scrubbed = scrub_gt_symbols(cleaned, gt_symbols)
        cleaned = _normalize_whitespace(cleaned)

    if len(cleaned) < filters.min_query_chars:
        return None, "query_too_short_after_scrub"
    if len(cleaned) > filters.max_query_chars:
        cleaned = cleaned[: filters.max_query_chars].rstrip() + "\n...[truncated]"

    return (
        SanitizedQuery(
            query=cleaned,
            query_type=query_type,
            paths_scrubbed=scrub,
            symbols_scrubbed=symbols_scrubbed,
            impl_sections_stripped=impl_sections_stripped,
            issue_numbers=issue_numbers,
            issue_urls=issue_urls,
        ),
        None,
    )


def _build_issue_query(issues: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for iss in issues:
        title = (iss.get("title") or "").strip()
        body = ISSUE_ENV_SECTION_RE.sub("", _clean_common_markdown(iss.get("body") or ""))
        if chunk := (f"{title}\n\n{body}".strip() if body else title):
            parts.append(chunk)
    return "\n\n---\n\n".join(parts)


def _build_pr_query(title: str, body: str, min_query_chars: int = 60) -> tuple[str, bool]:
    cleaned_body = _clean_common_markdown(body)
    for pat in (BEFORE_SUBMIT_BANNER_RE, PR_ALWAYS_STRIP_SECTION_RE, CHECKBOX_LINE_RE, PR_LINK_FOOTER_RE):
        cleaned_body = pat.sub("", cleaned_body)

    stripped_impl_body = PR_IMPL_LEAK_SECTION_RE.sub("", cleaned_body).strip()
    impl_stripped = False
    if stripped_impl_body != cleaned_body.strip():
        candidate = f"{title}\n\n{stripped_impl_body}".strip() if stripped_impl_body else title
        if len(stripped_impl_body) >= 40 and len(candidate) >= min_query_chars:
            cleaned_body = stripped_impl_body
            impl_stripped = True

    cleaned_body = cleaned_body.strip()
    return (f"{title}\n\n{cleaned_body}" if cleaned_body else title), impl_stripped


def _clean_common_markdown(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u2028", "\n").replace("\u2029", "\n").replace("\x85", "\n")
    for pat in (HTML_COMMENT_RE, DETAILS_ENV_RE, MD_IMAGE_RE):
        text = pat.sub("", text)
    return text


def scrub_paths_and_tracebacks(text: str, repo_files: frozenset[str]) -> str:
    """Mask explicit repository file paths, GitHub blob URLs, and traceback frame paths."""
    out = GH_BLOB_URL_RE.sub("<github-link>", text)
    out = PY_TRACEBACK_FILE_RE.sub('File "<file>", line <N>', out)
    out = STACK_FRAME_PATH_RE.sub("<file>", out)

    if repo_files and (tokens := set(re.findall(r"[A-Za-z0-9_.-]+\.[A-Za-z0-9]+", out))):
        for rf in repo_files:
            if rf.rsplit("/", 1)[-1] in tokens and rf in out:
                out = out.replace(rf, "<file>")
    return out


def scrub_gt_symbols(text: str, gt_symbols: Iterable[str]) -> tuple[str, bool]:
    """Mask exact ground-truth symbol references (qualified names and backticked identifiers)."""
    qualified_targets: set[str] = set()
    leaf_targets: set[str] = set()

    for raw in gt_symbols:
        sym = raw.strip()
        if not sym or sym.startswith("<"):
            continue
        if "." in sym or "::" in sym:
            qualified_targets.add(sym)
            leaf_targets.update(p for p in re.split(r"(?:\.|::)", sym) if _is_specific_identifier(p))
        elif _is_specific_identifier(sym):
            leaf_targets.add(sym)

    out, changed = text, False
    if qualified_targets:
        alt = "|".join(re.escape(s) for s in sorted(qualified_targets, key=len, reverse=True))
        out, n = re.subn(rf"`?(?:{alt})(?:\(\))?`?", "<symbol>", out)
        changed = changed or n > 0
    if leaf_targets:
        alt = "|".join(re.escape(s) for s in sorted(leaf_targets, key=len, reverse=True))
        out, n = re.subn(rf"`(?:{alt})(?:\(\))?`", "`<symbol>`", out)
        changed = changed or n > 0
    return out, changed


def _is_specific_identifier(ident: str) -> bool:
    return len(ident) >= 5 and ident.lower() not in GENERIC_SYMBOLS and ident.isascii() and ident.isidentifier()


def _normalize_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
    return re.sub(r"\n{4,}", "\n\n\n", text).strip()

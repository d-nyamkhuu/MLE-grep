"""Shared stdlib-first helpers for path normalization, env parsing, intervals and I/O."""

from __future__ import annotations

import json
import logging
import math
import os
import posixpath
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")

PARAPHRASE_STYLE_COLUMNS: tuple[str, ...] = (
    "query_terse_ide",
    "query_noisy_casual",
    "query_symptom_debug",
    "query_agent_handoff",
    "query_feature_plan",
    "query_arch_how",
)

_PR_NUM_RE = re.compile(r"(\d+)$")
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def repo_slug(repo: str) -> str:
    """Filesystem-safe slug for `owner/repo`."""
    return repo.replace("/", "__")


def normalize_rel_path(path: str, *, reject_escape: bool = False) -> str:
    """Normalize a repo-relative POSIX path via `posixpath.normpath`.

    Preserves dotfiles (e.g. `.github/workflows/ci.yml`), strips leading `/` and `./`,
    returns `""` for empty/`.` paths, and optionally returns `""` on `..` escapes.
    """
    p = (path or "").strip().replace("\\", "/").lstrip("/")
    if not p:
        return ""
    norm = posixpath.normpath(p)
    if norm == "." or (reject_escape and (norm == ".." or norm.startswith("../"))):
        return ""
    return norm


def env_str(name: str, default: str = "") -> str:
    val = os.environ.get(name)
    return val if val not in (None, "") else default


def env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    return int(val) if val not in (None, "") else default


def env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val in (None, ""):
        return default
    return val.strip().lower() not in ("0", "false", "no", "off")


def parse_confidence(value: Any) -> float | None:
    """Parse a finite confidence value and clamp to `[0.0, 1.0]`, returning `None` if invalid."""
    if value is None or isinstance(value, bool):
        return None
    try:
        c = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, c)) if math.isfinite(c) else None


def merge_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent 1-indexed inclusive `(start, end)` intervals."""
    if not intervals:
        return []
    ordered = sorted((min(s, e), max(s, e)) for s, e in intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe + 1:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def interval_length(intervals: Sequence[tuple[int, int]]) -> int:
    return sum(e - s + 1 for s, e in intervals)


def interval_intersection(a: Sequence[tuple[int, int]], b: Sequence[tuple[int, int]]) -> int:
    i = j = total = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if s <= e:
            total += e - s + 1
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def group_read_spans(read_spans: Iterable[Any]) -> dict[str, list[tuple[int, int]]]:
    """Group `ReadSpan` objects by normalized path and merge each file's line intervals."""
    by_file: dict[str, list[tuple[int, int]]] = {}
    for rs in read_spans:
        f = normalize_rel_path(rs.file)
        if f:
            by_file.setdefault(f, []).append((int(rs.start), int(rs.end)))
    return {f: merge_intervals(ivs) for f, ivs in by_file.items()}


def configure_logging(verbose: bool = False, *, quiet_http: bool = True) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    if quiet_http:
        for name in ("httpx", "httpx2", "httpcore"):  # the openai and huggingface_hub HTTP clients
            logging.getLogger(name).setLevel(logging.WARNING)


def iter_jsonl(path: Path, *, skip_invalid: bool = False) -> Iterator[dict[str, Any]]:
    """Stream non-empty JSON objects from a `.jsonl` file."""
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if not skip_invalid:
                    raise


def load_jsonl(path: Path, *, skip_invalid: bool = False) -> list[dict[str, Any]]:
    return list(iter_jsonl(path, skip_invalid=skip_invalid))


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via sibling `.tmp` + `Path.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from raw or markdown-fenced LLM output."""
    s = (text or "").strip()
    m = _FENCED_JSON_RE.search(s)
    if m:
        s = m.group(1)
    else:
        i, j = s.find("{"), s.rfind("}")
        if i != -1 and j > i:
            s = s[i : j + 1]
    obj = json.loads(s)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object, got {type(obj).__name__}")
    return obj


def pr_sort_key(task_id: str, repo: str, base_commit: str) -> tuple[str, int, str, str]:
    """Chronological `(repo, pr_num, base_commit, task_id)` key for fast git switches."""
    m = _PR_NUM_RE.search(task_id)
    return (repo, int(m.group(1)) if m else 0, base_commit, task_id)


def stratified_round_robin(groups: Mapping[str, Sequence[T]], limit: int) -> list[T]:
    """Pick up to `limit` items round-robin across sorted group keys."""
    keys = sorted(groups)
    picked: list[T] = []
    idx = 0
    while len(picked) < limit:
        added = False
        for k in keys:
            items = groups[k]
            if idx < len(items) and len(picked) < limit:
                picked.append(items[idx])
                added = True
        if not added:
            break
        idx += 1
    return picked


def format_budget_alert(submit_tool_name: str, *, header: str, stage3: bool) -> str:
    """Format the final-turn / context-budget alert banner."""
    if stage3:
        action = (
            f"DO NOT call any search/read/glob/list tool. Call `{submit_tool_name}` NOW with ONLY read-verified spans "
            "(or `spans=[]` if the requested feature/code does NOT exist in this repo) or the episode ends with 0 score."
        )
    else:
        action = (
            f"DO NOT call any search/read/glob/list tool. You MUST call `{submit_tool_name}` NOW with your best spans or the episode ends with 0 score."
        )
    return (
        "\n\n============================================================\n"
        f"{header}\n"
        f"{action}\n"
        "============================================================"
    )


def aggregate_episode_metrics(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate standard episode rollout metrics across a group of eval records."""
    n = len(items)
    if n == 0:
        return {}
    total_turns = sum(r["info"]["turns_used"] for r in items)
    total_calls = sum(r["info"]["total_tool_calls"] for r in items)
    out: dict[str, Any] = {
        "n": n,
        "avg_reward": round(sum(r["reward"]["total_reward"] for r in items) / n, 4),
        "avg_span_score": round(sum(r["reward"]["span_score"] for r in items) / n, 4),
        "avg_f1_file": round(sum(r["reward"]["f1_file"] for r in items) / n, 4),
        "avg_file_recall": round(sum(r["reward"]["file_recall"] for r in items) / n, 4),
        "avg_file_precision": round(sum(r["reward"]["file_precision"] for r in items) / n, 4),
        "avg_f1_span_hit": round(sum(r["reward"]["f1_span_hit"] for r in items) / n, 4),
        "avg_f1_line": round(sum(r["reward"]["f1_line"] for r in items) / n, 4),
        "avg_gt_spans_read": round(sum(r["reward"]["gt_spans_read_ratio"] for r in items) / n, 4),
        "submit_rate": round(sum(1 for r in items if r["info"]["reason"] == "submitted") / n, 4),
        "abstain_rate": round(sum(1 for r in items if r["reward"].get("abstained")) / n, 4),
        "malformed_rate": round(sum(1 for r in items if r["reward"]["malformed_calls"] > 0) / n, 4),
        "avg_fp_files": round(sum(r["reward"].get("fp_files", 0) for r in items) / n, 4),
        "avg_unread_files": round(sum(r["reward"].get("unread_submitted_files", 0) for r in items) / n, 4),
        "avg_turns": round(total_turns / n, 2),
        "avg_calls": round(total_calls / n, 2),
        "calls_per_turn": round(total_calls / max(1, total_turns), 2),
    }
    return out

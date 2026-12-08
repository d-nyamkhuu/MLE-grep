#!/usr/bin/env python3
"""Audit and denoise the training labels with an LLM auditor.

Audits the teacher rollouts (rollouts.py) against the training tasks, using `git show` snippets from the bare clones
in `data/repos` (no checkouts). The reported run used gpt-6.2-sol as the auditor.

    OPENAI_BASE_URL=... OPENAI_API_KEY=... python scripts/denoise.py
    python scripts/denoise.py --apply-only   # rebuild the outputs from the saved verdicts, no LLM calls

For every audited task (zero-file misses, low-recall partial misses, and tasks where the teacher
submitted >=1 extra non-neutral file), the privileged auditor inspects:
  - the evaluated paraphrased query AND original cleaned PR/issue query
  - `gt_files` & `gt_spans` with exact source lines at `base_commit`
  - existing static 1-hop `neutral_files`
  - the teacher's extra submitted files with exact submitted line snippets at `base_commit`

And classifies each task into:
  - `valid_clean`    : labels and query are clean; extra files are genuine false positives
  - `expand_neutral` : labels and query are clean, and >=1 extra file is valid context -> add to `neutral_files`
  - `repair_query`   : `gt_files` are valid, but the evaluated query dropped disambiguating scope -> repair query
  - `drop_noisy`     : unfixable noisy PR (bulk multi-topic PR, asks for stripped non-code file, or uninferable GT)

Deterministic post-validation enforces:
  - Promoted `neutral_files` exist at `base_commit`, are not in `gt_files`, are not unrequested test/doc/lock files,
    and are capped at `--max-promote-neutral` (default 4) per task.
  - Repaired queries contain zero `gt_files` path/filename leakage and zero placeholder tokens.
  - Before/after rescoring reports `file_precision`, `f1_file`, `span_score` and `fp_files` impact.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from openai import AsyncOpenAI, BadRequestError, OpenAIError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing
from mle_grep_env.llm import achat, make_async_client
from mle_grep_env.reward import RewardConfig, compute_reward
from mle_grep_env.utils import configure_logging

logger = logging.getLogger(__name__)

NON_CODE_PATH_RE = re.compile(
    r"(^|/)(tests?|__tests__|spec|docs?|examples?|benchmarks?|changelog|readme|license)(\.|/|$)"
    r"|(_test\.[^/]+$|\.spec\.[^/]+$|\.md$|\.rst$|\.txt$|\.lock$|package-lock\.json$|uv\.lock$|poetry\.lock$)",
    re.IGNORECASE,
)

PLACEHOLDER_RE = re.compile(r"<(?:file|path|symbol|func|class|method|line|n|url|link|github-link)>", re.IGNORECASE)

AUDITOR_SYSTEM_PROMPT = """\
You are a strict, expert code-localization dataset auditor for an ML/systems repository search benchmark (MLE-grep).

You receive a PRIVILEGED view of a single training task at `base_commit`:
- `evaluated_query`: the exact query given to a strong teacher model (`gpt-6.2-sol`)
- `original_query`: the cleaned original GitHub issue/PR text before paraphrasing
- `gt_files` & `gt_spans`: the ground-truth files/spans derived from the merged PR diff (production code only; tests/docs/lockfiles were stripped)
- `existing_neutral_files`: 1-hop static import neighbors already exempted from precision penalties
- `extra_submitted_files`: additional files (NOT in `gt_files` or `existing_neutral_files`) that `gpt-6.2-sol` submitted, along with the exact code snippets it pointed to

Your job is to diagnose label noise vs genuine model errors with HIGH precision and conservatism.

Return ONLY valid JSON with this exact schema:
{
  "verdict": "valid_clean" | "expand_neutral" | "repair_query" | "drop_noisy",
  "ambiguity_issue": "none" | "missing_backend_or_scope" | "asks_about_stripped_noncode_file" | "bulk_unrelated_pr" | "hindsight_or_uninferable",
  "reason": "1-2 concise technical sentences explaining the diagnosis.",
  "extra_file_judgments": [
    {
      "file": "<exact relative path from extra_submitted_files>",
      "label": "valid_neutral" | "genuine_fp" | "missing_gt",
      "why": "brief 5-15 word reason"
    }
  ],
  "repaired_query": null
}

Strict labeling rules:
1. `extra_file_judgments` MUST cover every file listed in `extra_submitted_files` (empty list if none).
2. Mark an extra file `valid_neutral` ONLY IF an expert engineer answering `evaluated_query` genuinely needs or would reasonably return that file as tightly coupled context:
   - direct caller/entrypoint/dispatcher/router/registry that invokes or wires the `gt_files` logic
   - cross-language binding counterpart (e.g., Python wrapper <-> C++/CUDA/Rust kernel/pybind)
   - interface/base-class/config/CLI parser directly defining the flag, option, or contract asked about
   - symmetric companion file that ALSO genuinely answers `evaluated_query` as written
   Be CONSERVATIVE: mark `genuine_fp` for broad utility files, generic `__init__.py` re-exports without logic, loosely related siblings, wrong backends, or test/doc files not asked for.
3. Mark `missing_gt` if `evaluated_query` primarily asks about that extra file (e.g., `pyproject.toml`, `README.md`, or a primary implementation file) rather than `gt_files`.
4. Choose `verdict`:
   - `drop_noisy`: Use when the task is fundamentally broken/unfixable:
     * `asks_about_stripped_noncode_file`: query mainly asks about docs, README, packaging (`pyproject.toml`/setup/CI/lockfiles), or unit tests that were stripped from `gt_files`
     * `bulk_unrelated_pr`: PR was a sprawling typo/cleanup/multi-topic PR where `gt_files` are scattered/unrelated to the query
     * `hindsight_or_uninferable`: `gt_files` cannot reasonably be localized from any realistic pre-discovery query without leaking internal symbols/paths
   - `repair_query`: Use when `gt_files` ARE a coherent, localized target, BUT `evaluated_query` is underspecified or dropped a critical disambiguating detail that IS present in `original_query` or externally visible (e.g., omitted the specific backend like `vLLM`, `CUDA`, `MLX`, `HuggingFace`, model family, CLI flag, or error symptom), causing `sol` to miss `gt_files` or hit wrong backends.
     * When `verdict == "repair_query"`, provide `repaired_query` as a realistic PRE-DISCOVERY query in the same tone/style as `evaluated_query`.
     * NEVER include repository file paths, filenames, line numbers, PR numbers, private/internal helper names, or placeholders like `<file>`.
     * DO include the missing externally visible scope (backend, framework, component, flag, config, or symptom).
     * Even if `verdict == "repair_query"`, still judge any `extra_submitted_files` accurately.
   - `expand_neutral`: Use when `evaluated_query` and `gt_files` are well-specified AND at least one extra file is `valid_neutral`. Set `repaired_query` to `null`.
   - `valid_clean`: Use when `evaluated_query` and `gt_files` are clean and all extra files (if any) are `genuine_fp`. Set `repaired_query` to `null`.
"""


def _norm_path(p: str) -> str:
    return p.strip().lstrip("./")


def _repo_bare_path(repos_dir: Path, repo: str) -> Path:
    return repos_dir / f"{repo.replace('/', '__')}.git"


@lru_cache(maxsize=16384)
def _git_file_lines(bare_repo: str, commit: str, rel_path: str) -> tuple[str, ...] | None:
    """Read file content directly from bare git repo at `commit:rel_path` without checkout."""
    try:
        proc = subprocess.run(
            ["git", "--git-dir", bare_repo, "show", f"{commit}:{rel_path}"],
            capture_output=True,
            timeout=10,
        )
        if proc.returncode != 0:
            return None
        # Skip binary blobs
        if b"\x00" in proc.stdout[:2048]:
            return None
        text = proc.stdout.decode("utf-8", errors="replace")
        return tuple(text.splitlines())
    except Exception:
        return None


@lru_cache(maxsize=32768)
def _git_file_exists(bare_repo: str, commit: str, rel_path: str) -> bool:
    try:
        proc = subprocess.run(
            ["git", "--git-dir", bare_repo, "cat-file", "-e", f"{commit}:{rel_path}"],
            capture_output=True,
            timeout=5,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _format_spans_excerpt(
    bare_repo: Path,
    commit: str,
    rel_path: str,
    intervals: Sequence[tuple[int, int]],
    *,
    pad: int = 3,
    max_lines: int = 40,
    max_chars: int = 1800,
) -> str:
    lines = _git_file_lines(str(bare_repo), commit, rel_path)
    if lines is None:
        return "  <file not found or binary at base_commit>"
    n = len(lines)
    if not intervals:
        intervals = [(1, min(n, 25))]
    # Merge overlapping padded intervals
    padded = sorted((max(1, min(s, e) - pad), min(n, max(s, e) + pad)) for s, e in intervals)
    merged: list[tuple[int, int]] = []
    for s, e in padded:
        if merged and s <= merged[-1][1] + 2:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    out_lines: list[str] = []
    used_lines = 0
    used_chars = 0
    for s, e in merged:
        if used_lines >= max_lines or used_chars >= max_chars:
            out_lines.append("  ... <truncated>")
            break
        out_lines.append(f"  @@ lines {s}-{e} (of {n}) @@")
        for ln in range(s, e + 1):
            if used_lines >= max_lines or used_chars >= max_chars:
                out_lines.append("  ... <truncated>")
                break
            txt = lines[ln - 1]
            if len(txt) > 180:
                txt = txt[:177] + "..."
            formatted = f"  {ln:5d}: {txt}"
            out_lines.append(formatted)
            used_lines += 1
            used_chars += len(formatted) + 1
    return "\n".join(out_lines)


def _group_spans_by_file(spans: Sequence[dict[str, Any]]) -> dict[str, list[tuple[int, int]]]:
    by_f: dict[str, list[tuple[int, int]]] = {}
    for sp in spans:
        if not isinstance(sp, dict) or not sp.get("file"):
            continue
        f = _norm_path(str(sp["file"]))
        try:
            s = int(sp.get("start", sp.get("start_line", 1)))
            e = int(sp.get("end", sp.get("end_line", s)))
        except (TypeError, ValueError):
            s, e = 1, 1
        by_f.setdefault(f, []).append((max(1, s), max(1, e)))
    return by_f


def _build_audit_user_prompt(
    train_row: dict[str, Any],
    sol_row: dict[str, Any],
    repos_dir: Path,
    extra_files: list[str],
) -> str:
    repo = str(train_row["repo"])
    commit = str(train_row["base_commit"])
    bare = _repo_bare_path(repos_dir, repo)
    q_col = str(sol_row.get("query_source_col") or "query")
    eval_q = str(train_row.get(q_col) or train_row.get("query") or "").strip()
    orig_q = str(train_row.get("query") or "").strip()
    if len(orig_q) > 1800:
        orig_q = orig_q[:1800] + "\n... <truncated>"

    rew = sol_row.get("reward") or {}
    gt_files = [_norm_path(f) for f in (train_row.get("gt_files") or []) if f]
    neut_files = [_norm_path(f) for f in (train_row.get("neutral_files") or []) if f]
    gt_by_f = _group_spans_by_file(train_row.get("gt_spans") or [])
    sub_by_f = _group_spans_by_file(sol_row.get("submitted_spans") or [])

    parts: list[str] = [
        f"task_id: {train_row['task_id']}",
        f"repo: {repo} | language: {train_row.get('language')} | query_type: {train_row.get('query_type')} | changed_lines: {train_row.get('changed_lines')}",
        f"query_source_col: {q_col}",
        f"sol_metrics: f1_file={rew.get('f1_file', 0):.3f}, file_recall={rew.get('file_recall', 0):.3f}, file_precision={rew.get('file_precision', 0):.3f}, span_score={rew.get('span_score', 0):.3f}",
        "",
        "=== EVALUATED QUERY (what gpt-6.2-sol saw) ===",
        eval_q,
        "",
        "=== ORIGINAL CLEANED PR/ISSUE QUERY ===",
        orig_q,
        "",
        f"=== EXISTING STATIC NEUTRAL FILES ({len(neut_files)}) ===",
        ", ".join(neut_files[:20]) if neut_files else "(none)",
        "",
        f"=== GROUND TRUTH FILES & SPANS ({len(gt_files)}) ===",
    ]
    for gf in gt_files[:6]:
        ivs = gt_by_f.get(gf, [])
        span_desc = ", ".join(f"{s}-{e}" for s, e in ivs[:6]) if ivs else "whole"
        parts.append(f"\n[GT] {gf} (spans: {span_desc})")
        parts.append(_format_spans_excerpt(bare, commit, gf, ivs, max_lines=38, max_chars=1600))
    if len(gt_files) > 6:
        parts.append(f"\n... (+{len(gt_files) - 6} more GT files: {', '.join(gt_files[6:12])})")

    parts.append(f"\n=== EXTRA SUBMITTED FILES BY gpt-6.2-sol ({len(extra_files)}) ===")
    if not extra_files:
        parts.append("(none)")
    else:
        for ef in extra_files[:8]:
            ivs = sub_by_f.get(ef, [])
            span_desc = ", ".join(f"{s}-{e}" for s, e in ivs[:6]) if ivs else "1-25"
            parts.append(f"\n[EXTRA] {ef} (submitted spans: {span_desc})")
            parts.append(_format_spans_excerpt(bare, commit, ef, ivs, max_lines=28, max_chars=1200))

    return "\n".join(parts)


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def _has_gt_path_leak(query: str, gt_files: Sequence[str]) -> bool:
    ql = query.lower()
    if PLACEHOLDER_RE.search(query):
        return True
    for gf in gt_files:
        p = _norm_path(gf).lower()
        if p in ql:
            return True
        name = PurePosixPath(p).name
        # Flag exact filename with extension (e.g., `vllm_causallms.py`, `kv_cache.cu`)
        if len(name) >= 6 and name in ql:
            return True
    return False


def _query_asks_for_noncode(query: str) -> bool:
    ql = query.lower()
    return any(
        kw in ql
        for kw in ("readme", "documentation", "pyproject.toml", "setup.py", "cargo.toml", "dockerfile", "unit test", "pytest")
    )


def _validate_and_postprocess(
    raw_obj: dict[str, Any],
    train_row: dict[str, Any],
    sol_row: dict[str, Any],
    extra_files: list[str],
    repos_dir: Path,
    max_promote_neutral: int,
) -> dict[str, Any]:
    verdict = str(raw_obj.get("verdict") or "valid_clean").strip()
    if verdict not in ("valid_clean", "expand_neutral", "repair_query", "drop_noisy"):
        verdict = "valid_clean"

    ambiguity = str(raw_obj.get("ambiguity_issue") or "none").strip()
    reason = str(raw_obj.get("reason") or "").strip()[:500]
    gt_files = [_norm_path(f) for f in (train_row.get("gt_files") or []) if f]
    gt_set = set(gt_files)
    existing_neut = {_norm_path(f) for f in (train_row.get("neutral_files") or []) if f}
    extra_set = set(extra_files)
    bare = _repo_bare_path(repos_dir, str(train_row["repo"]))
    commit = str(train_row["base_commit"])
    q_col = str(sol_row.get("query_source_col") or "query")
    eval_q = str(train_row.get(q_col) or train_row.get("query") or "")
    allow_noncode = _query_asks_for_noncode(eval_q)

    judgments_clean: list[dict[str, str]] = []
    promoted_neutrals: list[str] = []
    missing_gt_files: list[str] = []
    seen_j: set[str] = set()

    for item in raw_obj.get("extra_file_judgments") or []:
        if not isinstance(item, dict) or not item.get("file"):
            continue
        f = _norm_path(str(item["file"]))
        if f not in extra_set or f in seen_j:
            continue
        seen_j.add(f)
        lbl = str(item.get("label") or "genuine_fp").strip()
        if lbl not in ("valid_neutral", "genuine_fp", "missing_gt"):
            lbl = "genuine_fp"
        why = str(item.get("why") or "").strip()[:200]
        judgments_clean.append({"file": f, "label": lbl, "why": why})

        if lbl == "valid_neutral":
            if (
                f not in gt_set
                and f not in existing_neut
                and (allow_noncode or not NON_CODE_PATH_RE.search(f))
                and _git_file_exists(str(bare), commit, f)
                and len(promoted_neutrals) < max_promote_neutral
            ):
                promoted_neutrals.append(f)
        elif lbl == "missing_gt":
            missing_gt_files.append(f)

    repaired_q_raw = raw_obj.get("repaired_query")
    repaired_q: str | None = None
    repair_rejected_reason: str | None = None
    if verdict == "repair_query" and isinstance(repaired_q_raw, str):
        cand = repaired_q_raw.strip()
        if len(cand) < 15 or len(cand) > 650:
            repair_rejected_reason = f"bad_length({len(cand)})"
        elif _has_gt_path_leak(cand, gt_files):
            repair_rejected_reason = "gt_path_or_placeholder_leak"
        else:
            repaired_q = cand

    # Reconcile verdict if expand_neutral had 0 surviving promoted files or repair_query failed validation
    if verdict == "expand_neutral" and not promoted_neutrals:
        verdict = "valid_clean"
    if verdict == "repair_query" and repaired_q is None:
        verdict = "expand_neutral" if promoted_neutrals else "valid_clean"

    rew = sol_row.get("reward") or {}
    return {
        "task_id": str(train_row["task_id"]),
        "repo": str(train_row["repo"]),
        "base_commit": commit,
        "language": str(train_row.get("language") or ""),
        "query_type": str(train_row.get("query_type") or ""),
        "query_source_col": q_col,
        "sol_f1_file": round(float(rew.get("f1_file", 0.0)), 4),
        "sol_file_recall": round(float(rew.get("file_recall", 0.0)), 4),
        "sol_file_precision": round(float(rew.get("file_precision", 0.0)), 4),
        "sol_span_score": round(float(rew.get("span_score", 0.0)), 4),
        "n_extra_submitted": len(extra_files),
        "verdict": verdict,
        "ambiguity_issue": ambiguity,
        "reason": reason,
        "promoted_neutral_files": promoted_neutrals,
        "missing_gt_files": missing_gt_files,
        "repaired_query": repaired_q,
        "repair_rejected_reason": repair_rejected_reason,
        "extra_file_judgments": judgments_clean,
    }


async def _call_auditor_once(
    client: AsyncOpenAI,
    *,
    model: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    max_attempts: int = 3,
) -> dict[str, Any] | None:
    """Ask the auditor for a JSON verdict; retry when the reply is not parseable JSON.
    Rate limits and server errors are retried inside the SDK client."""
    messages = [{"role": "system", "content": AUDITOR_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
    response_format: dict[str, str] | None = {"type": "json_object"}
    for attempt in range(1, max_attempts + 1):
        try:
            msg = await achat(
                client, model, messages, temperature=temperature, max_tokens=max_tokens, response_format=response_format
            )
        except BadRequestError as exc:
            if response_format is not None and "response_format" in str(exc):
                response_format = None  # server without JSON mode
                continue
            logger.warning("Auditor request rejected: %s", exc)
            return None
        except OpenAIError as exc:
            logger.warning("Auditor request failed: %s", exc)
            return None
        content = msg.get("content") or ""
        parsed = _extract_json_obj(content)
        if parsed is not None:
            return parsed
        logger.warning("Attempt %d returned unparseable JSON (len=%d)", attempt, len(content))
    return None


def _select_audit_candidates(
    train_by_id: dict[str, dict[str, Any]],
    sol_rows: list[dict[str, Any]],
    scope: str,
) -> list[tuple[dict[str, Any], dict[str, Any], list[str], str]]:
    """Return `(train_row, sol_row, extra_files, bucket)` sorted with highest-value buckets first."""
    candidates: list[tuple[int, dict[str, Any], dict[str, Any], list[str], str]] = []
    for sol in sol_rows:
        tid = str(sol["task_id"])
        tr = train_by_id.get(tid)
        if tr is None:
            continue
        rew = sol.get("reward") or {}
        f1 = float(rew.get("f1_file", 0.0))
        fr = float(rew.get("file_recall", 0.0))
        fp = float(rew.get("file_precision", 0.0))
        gt_set = {_norm_path(f) for f in (tr.get("gt_files") or []) if f}
        neut_set = {_norm_path(f) for f in (tr.get("neutral_files") or []) if f}
        sub_files = sorted(
            {
                _norm_path(str(sp["file"]))
                for sp in (sol.get("submitted_spans") or [])
                if isinstance(sp, dict) and sp.get("file")
            }
            - gt_set
            - neut_set
        )
        # Prioritize non-test/non-doc files first when truncating to top 8
        sub_files.sort(key=lambda p: (1 if NON_CODE_PATH_RE.search(p) else 0, p))

        if f1 == 0.0:
            candidates.append((0, tr, sol, sub_files, "zero_file"))
        elif fr < 0.5:
            candidates.append((1, tr, sol, sub_files, "low_rec"))
        elif sub_files and (scope == "all_imperfect" or fp < 0.75):
            candidates.append((2, tr, sol, sub_files, "extra_files"))

    # Stratified interleave across buckets when running small `--limit` pilots!
    by_bucket: dict[str, list[tuple[dict[str, Any], dict[str, Any], list[str], str]]] = {
        "zero_file": [],
        "low_rec": [],
        "extra_files": [],
    }
    for _, tr, sol, extra, b in candidates:
        by_bucket[b].append((tr, sol, extra, b))

    # Interleave: 25% zero_file, 15% low_rec, 60% extra_files when sampling a pilot, then drain all
    ordered: list[tuple[dict[str, Any], dict[str, Any], list[str], str]] = []
    ptrs = {k: 0 for k in by_bucket}
    pattern = ("zero_file", "extra_files", "extra_files", "low_rec", "extra_files", "zero_file", "extra_files", "extra_files")
    while any(ptrs[k] < len(by_bucket[k]) for k in by_bucket):
        progressed = False
        for k in pattern:
            if ptrs[k] < len(by_bucket[k]):
                ordered.append(by_bucket[k][ptrs[k]])
                ptrs[k] += 1
                progressed = True
        if not progressed:
            break
    return ordered


def _rescore_before_after(
    train_by_id: dict[str, dict[str, Any]],
    sol_by_id: dict[str, dict[str, Any]],
    audits_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Quantify exact impact of promoted `neutral_files` and `drop_noisy` on the reward metrics."""
    cfg = RewardConfig.teacher_mode()

    before_all = []
    after_all = []
    before_kept = []
    after_kept = []
    fp_before_kept = 0
    fp_after_kept = 0

    for tid, aud in audits_by_id.items():
        tr = train_by_id.get(tid)
        sol = sol_by_id.get(tid)
        if not tr or not sol:
            continue
        pred = sol.get("submitted_spans") or []
        gt_f = tr.get("gt_files") or []
        gt_s = tr.get("gt_spans") or []
        neut_old = list(tr.get("neutral_files") or [])
        promoted = list(aud.get("promoted_neutral_files") or [])
        if aud.get("verdict") == "drop_noisy":
            promoted = []
        elif aud.get("verdict") == "repair_query":
            promoted = promoted[:2]
        neut_new = list(dict.fromkeys(neut_old + promoted))

        b_std = compute_reward(pred, gt_f, gt_s, neut_old, cfg=cfg)
        a_std = compute_reward(pred, gt_f, gt_s, neut_new, cfg=cfg)

        before_all.append(b_std)
        after_all.append(a_std)
        if aud.get("verdict") != "drop_noisy":
            before_kept.append(b_std)
            after_kept.append(a_std)
            fp_before_kept += b_std.fp_files
            fp_after_kept += a_std.fp_files

    def _agg(lst: list[Any]) -> dict[str, float]:
        n = max(1, len(lst))
        return {
            "n": len(lst),
            "avg_span_score": round(sum(x.span_score for x in lst) / n, 4),
            "avg_f1_file": round(sum(x.f1_file for x in lst) / n, 4),
            "avg_file_precision": round(sum(x.file_precision for x in lst) / n, 4),
            "avg_file_recall": round(sum(x.file_recall for x in lst) / n, 4),
            "avg_f1_line": round(sum(x.f1_line for x in lst) / n, 4),
        }

    nk = max(1, len(before_kept))
    return {
        "audited_all_before": _agg(before_all),
        "audited_all_after_neutral": _agg(after_all),
        "audited_kept_before": _agg(before_kept),
        "audited_kept_after_neutral": _agg(after_kept),
        "avg_fp_files_kept_before": round(fp_before_kept / nk, 3),
        "avg_fp_files_kept_after": round(fp_after_kept / nk, 3),
        "fp_files_eliminated_total": fp_before_kept - fp_after_kept,
    }


def apply_audits_to_parquet(
    train_rows: list[dict[str, Any]],
    audits_by_id: dict[str, dict[str, Any]],
    out_parquet: Path,
    out_drop_ids: Path,
) -> dict[str, int]:
    """Write denoised Parquet (preserving exact canonical schema) and drop-IDs JSON."""
    drop_ids: list[str] = []
    updated_rows: list[dict[str, Any]] = []
    n_neutral_updated = 0
    n_query_repaired = 0
    total_promoted = 0

    for row in train_rows:
        tid = str(row["task_id"])
        aud = audits_by_id.get(tid)
        new_row = dict(row)
        if aud is not None:
            verdict = aud.get("verdict")
            if verdict == "drop_noisy":
                drop_ids.append(tid)
            else:
                promoted = list(aud.get("promoted_neutral_files") or [])
                if verdict == "repair_query":
                    promoted = promoted[:2]
                if promoted:
                    merged_neut = list(dict.fromkeys(list(row.get("neutral_files") or []) + promoted))
                    new_row["neutral_files"] = merged_neut
                    n_neutral_updated += 1
                    total_promoted += len(promoted)
                rep_q = aud.get("repaired_query")
                q_col = str(aud.get("query_source_col") or "")
                if verdict == "repair_query" and rep_q and q_col in new_row:
                    new_row[q_col] = rep_q
                    n_query_repaired += 1
        updated_rows.append(new_row)

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(updated_rows), out_parquet, compression="zstd")
    out_drop_ids.parent.mkdir(parents=True, exist_ok=True)
    out_drop_ids.write_text(json.dumps(sorted(set(drop_ids)), indent=2) + "\n", encoding="utf-8")

    return {
        "total_train_rows": len(updated_rows),
        "drop_noisy_count": len(set(drop_ids)),
        "rows_with_promoted_neutral": n_neutral_updated,
        "total_promoted_neutral_files": total_promoted,
        "rows_with_repaired_query": n_query_repaired,
    }


async def run_audit_async(args: argparse.Namespace) -> None:
    train_rows = pq.read_table(args.train_parquet).to_pylist()
    train_by_id = {str(r["task_id"]): r for r in train_rows}

    sol_rows: list[dict[str, Any]] = []
    seen_sol: set[str] = set()
    for p in args.sol_jsonl:
        if not p.exists():
            logger.warning("Skipping missing sol JSONL: %s", p)
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                tid = str(obj["task_id"])
                if tid not in seen_sol:
                    seen_sol.add(tid)
                    sol_rows.append(obj)
    sol_by_id = {str(r["task_id"]): r for r in sol_rows}

    audits_by_id: dict[str, dict[str, Any]] = {}
    if args.out_audit_jsonl.exists():
        with args.out_audit_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    audits_by_id[str(rec["task_id"])] = rec
                except json.JSONDecodeError:
                    continue
        logger.info("Resumed %d existing audit records from %s", len(audits_by_id), args.out_audit_jsonl)

    candidates = _select_audit_candidates(train_by_id, sol_rows, args.audit_scope)
    if args.limit > 0:
        candidates = candidates[: args.limit]
    todo = [c for c in candidates if str(c[0]["task_id"]) not in audits_by_id]

    bucket_counts = Counter(c[3] for c in candidates)
    logger.info(
        "Loaded %d train rows, %d sol rollouts | audit candidates=%d %s | already_done=%d | todo=%d",
        len(train_rows),
        len(sol_rows),
        len(candidates),
        dict(bucket_counts),
        len(candidates) - len(todo),
        len(todo),
    )

    if todo and not args.apply_only:
        args.out_audit_jsonl.parent.mkdir(parents=True, exist_ok=True)
        sem = asyncio.Semaphore(args.concurrency)
        write_lock = asyncio.Lock()
        t0 = time.monotonic()
        done_new = 0
        failed = 0

        async with make_async_client(args.base_url, args.api_key, timeout=args.timeout_seconds) as client:
            out_fh = args.out_audit_jsonl.open("a", encoding="utf-8")

            async def _worker(item: tuple[dict[str, Any], dict[str, Any], list[str], str]) -> None:
                nonlocal done_new, failed
                tr, sol, extra, bucket = item
                async with sem:
                    user_prompt = await asyncio.to_thread(
                        _build_audit_user_prompt, tr, sol, args.repos_dir, extra
                    )
                    raw = await _call_auditor_once(
                        client,
                        model=args.model,
                        user_prompt=user_prompt,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                    )
                    if raw is None:
                        failed += 1
                        return
                    rec = await asyncio.to_thread(
                        _validate_and_postprocess,
                        raw,
                        tr,
                        sol,
                        extra,
                        args.repos_dir,
                        args.max_promote_neutral,
                    )
                    rec["bucket"] = bucket
                    rec["auditor_model"] = args.model
                    async with write_lock:
                        out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out_fh.flush()
                        audits_by_id[rec["task_id"]] = rec
                        done_new += 1
                        if done_new % args.log_every == 0 or done_new == len(todo):
                            elapsed = max(1e-3, time.monotonic() - t0)
                            rate = done_new / elapsed
                            eta_m = (len(todo) - done_new) / max(1e-3, rate) / 60.0
                            v_cnt = Counter(a["verdict"] for a in audits_by_id.values())
                            logger.info(
                                "Audit progress: %d/%d new (%d total, %d failed) | %.2f/s | ETA %.1fm | verdicts=%s",
                                done_new,
                                len(todo),
                                len(audits_by_id),
                                failed,
                                rate,
                                eta_m,
                                dict(v_cnt),
                            )

            try:
                await asyncio.gather(*(_worker(it) for it in todo))
            finally:
                out_fh.close()

    # Apply & summarize
    apply_stats = apply_audits_to_parquet(
        train_rows=train_rows,
        audits_by_id=audits_by_id,
        out_parquet=args.out_denoised_parquet,
        out_drop_ids=args.out_drop_ids,
    )
    rescore_stats = _rescore_before_after(train_by_id, sol_by_id, audits_by_id)
    verdicts_by_bucket: dict[str, dict[str, int]] = {}
    for a in audits_by_id.values():
        b = str(a.get("bucket") or "unknown")
        verdicts_by_bucket.setdefault(b, {})
        v = str(a.get("verdict") or "unknown")
        verdicts_by_bucket[b][v] = verdicts_by_bucket[b].get(v, 0) + 1

    summary = {
        "model": args.model,
        "n_audited": len(audits_by_id),
        "verdict_counts": dict(Counter(a["verdict"] for a in audits_by_id.values())),
        "ambiguity_counts": dict(Counter(a["ambiguity_issue"] for a in audits_by_id.values())),
        "verdicts_by_bucket": verdicts_by_bucket,
        "apply_stats": apply_stats,
        "rescore_before_after": rescore_stats,
    }
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    configure_logging()

    p = argparse.ArgumentParser(description="Privileged LLM ground-truth auditor, neutral_files expander & query repairer.")
    p.add_argument("--train-parquet", type=Path, default=Path("data/dataset/train.parquet"))
    p.add_argument(
        "--sol-jsonl",
        type=Path,
        nargs="+",
        default=[Path("data/rollouts/teacher_train.jsonl")],
        help="Teacher rollout JSONL files (rollouts.py)",
    )
    p.add_argument("--repos-dir", type=Path, default=Path("data/repos"))
    p.add_argument("--out-audit-jsonl", type=Path, default=Path("data/denoised/audit.jsonl"), help="Auditor verdicts; reruns resume from it")
    p.add_argument("--out-denoised-parquet", type=Path, default=Path("data/denoised/train.parquet"))
    p.add_argument("--out-drop-ids", type=Path, default=Path("data/denoised/drop_ids.json"))
    p.add_argument("--out-summary", type=Path, default=Path("data/denoised/summary.json"))
    p.add_argument("--base-url", default=None, help="Default: $OPENAI_BASE_URL")
    p.add_argument("--model", default="gpt-6.2-sol", help="Auditor model")
    p.add_argument("--api-key", default=None, help="Default: $OPENAI_API_KEY")
    p.add_argument("--audit-scope", choices=["all_imperfect", "high_impact"], default="all_imperfect")
    p.add_argument("--max-promote-neutral", type=int, default=4)
    p.add_argument("--concurrency", type=int, default=20)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=1500)
    p.add_argument("--timeout-seconds", type=float, default=90.0)
    p.add_argument("--limit", type=int, default=0, help="0 = all eligible candidates")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--apply-only", action="store_true", help="Skip LLM calls; only apply the verdicts already in --out-audit-jsonl")
    args = p.parse_args()

    asyncio.run(run_audit_async(args))


if __name__ == "__main__":
    main()

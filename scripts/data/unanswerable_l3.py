#!/usr/bin/env python3
"""Generate HARD read-mandatory unanswerable tasks with ZERO fake identifiers.

Defeats the 1-grep shortcut ("grep coined_symbol -> 0 hits -> abstain") by ensuring
EVERY technical identifier named in the query ACTUALLY EXISTS in the repository (`rg > 0`),
forcing the agent to open & read real files and trace call paths before concluding absence.

Two hard archetypes:
1. `cross_component_unwired`:
   Names a REAL symbol/feature `A` from File 1 and a REAL class/function `B` from File 2,
   asking where `B` invokes/uses `A` (verified: `A` exists in repo, `B` exists in repo,
   `A` is NOT referenced in File 2, and LLM audit confirms `B` does not call/wire `A`).
2. `behavioral_absence_real_symbols`:
   Grounds in a REAL inspected function/class `B` and asks in plain behavioral/domain terms
   where `B` handles a plausible edge case, invariant, or mode it does NOT implement —
   with ZERO coined `snake_case`, `--cli-flags`, or invented class names (every code-like
   identifier in the query is programmatically verified to exist in the repo via `rg`!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # run without installing
from mle_grep_env.checkout_pool import CheckoutPool
from mle_grep_env.llm import chat, make_client
from mle_grep_env.utils import extract_json_object

MODEL = "gpt-6.2-sol"

STYLES: list[tuple[str, str]] = [
    ("symptom_debug", "Engineer debugging a behavior/bug in 2-3 crisp sentences."),
    ("arch_how", "Architecture comprehension question ('How/where does X handle Y?') in 1-2 sentences."),
    ("terse_ide", "Short, blunt lowercase IDE/Slack search query (10-20 words)."),
    ("noisy_casual", "Rough telegraphic dev note (12-26 words) with casual shorthand."),
    ("feature_plan", "Engineer scoping a change asking where a behavior is wired (1-2 sentences)."),
    ("agent_handoff", "Direct imperative search instruction from parent coding agent to subagent (1-2 sentences)."),
]

FORBIDDEN_GIVEAWAYS = (
    "non-existent",
    "nonexistent",
    "does it exist",
    "if it exists",
    "if implemented",
    "if supported",
    "whether this repo",
    "whether it supports",
    "hypothetical",
    "doesn't exist",
    "does not exist",
    "not implemented",
    "is there support",
    "check if",
)

GEN_HARD_SYSTEM = """\
You generate HARD, READ-MANDATORY UNANSWERABLE repository code-search queries.
CRITICAL GOAL: A search agent MUST NOT be able to solve these with a single 0-hit grep!
Therefore, you are STRICTLY FORBIDDEN from inventing fake function names, fake class names, fake CLI flags (`--foo-bar`), or fake config/env names!

Every single code identifier you mention in the query MUST be a REAL symbol copied verbatim from the provided code snippets!

You will receive 2-3 REAL source files from the same commit and a list of requested slots of two archetypes:
1. `cross_component_unwired`:
   - Pick a REAL symbol/feature/option `real_sym_a` from File 1 and a REAL class/function/handler `real_sym_b` from File 2 (where File 2 does NOT call or use `real_sym_a`).
   - Ask naturally where/how `real_sym_b` calls, forwards, or applies `real_sym_a` (so grepping BOTH `real_sym_a` and `real_sym_b` returns real matches across the repo — the agent MUST read File 2 to discover `real_sym_b` never wires or calls `real_sym_a`!).
2. `behavioral_absence_real_symbols`:
   - Pick a REAL function/class `real_sym_b` from one of the provided files.
   - Read its actual implementation carefully and identify a plausible, concrete **behavior, edge-case guard, retry/fallback, validation, or protocol handling** that it clearly does NOT implement (e.g., stripping IPv6 brackets, retrying on partial reads, enforcing a rate limit, handling symlink loops, preserving permissions, deduplicating concurrent requests, etc.).
   - Ask in plain behavioral terms where `real_sym_b` handles that behavior — using ONLY real identifiers from the snippet (NO invented snake_case names, NO invented `--flags`, NO invented CamelCase classes!).

Return ONLY valid JSON:
{
  "items": [
    {
      "slot_id": 0,
      "query": "...",
      "real_symbols_mentioned": ["ExactRealSymbol1", "ExactRealSymbol2"],
      "target_file_checked": "exact/path/of/file2.py",
      "missing_behavior_keywords": ["keyword1", "keyword2"],
      "rationale": "1 concise sentence explaining why reading target_file_checked proves this interaction/behavior is absent."
    }
  ]
}

STRICT RULES:
- NEVER mention file paths (`foo/bar.py`) inside `query`.
- NEVER use giveaway phrasing ("does it exist", "if implemented", "check if", "not implemented", "non-existent"). Write as a developer assuming the behavior is there!
- NEVER invent ANY fake snake_case symbol, fake CamelCase class, or fake `--cli-flag`!
"""

AUDIT_HARD_SYSTEM = """\
You are a strict code verification auditor.
You are given a code-search query, a claimed absence rationale, the actual content of the real target file, and repo-wide ripgrep hits for the behavior keywords.
Judge whether the specific behavior or cross-component wiring asked about in the query is TRULY ABSENT at this commit.
Return ONLY valid JSON:
{"truly_unanswerable": true, "reason": "1 concise sentence"}
If the requested behavior/wiring IS actually implemented in the target file or elsewhere in the ripgrep matches, return {"truly_unanswerable": false, "reason": "..."}.
"""


_parse_json = extract_json_object


def _call_llm(client: OpenAI, system: str, user: str, temperature: float = 0.7, max_tokens: int = 2400) -> str:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return str(chat(client, MODEL, msgs, temperature=temperature, max_tokens=max_tokens).get("content") or "")


def _rg_hits(root: Path, pattern: str, max_hits: int = 6, path: str | None = None) -> list[str]:
    if not pattern or len(pattern.strip()) < 3:
        return []
    cmd = ["rg", "--no-heading", "--line-number", "--with-filename", "-F", "-m", "2", pattern.strip()]
    if path:
        cmd.append(path)
    try:
        proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, timeout=8)
        if proc.returncode not in (0, 1):
            return []
        return [ln[:200] for ln in proc.stdout.splitlines() if ln][:max_hits]
    except Exception:
        return []


def _rg_exists_ci(root: Path, token: str) -> bool:
    if not token or len(token) < 3:
        return True
    try:
        proc = subprocess.run(
            ["rg", "-q", "-i", "-F", token],
            cwd=str(root),
            capture_output=True,
            timeout=6,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _extract_code_like_tokens(query: str) -> list[str]:
    """Extract snake_case identifiers, --cli-flags, and backticked identifiers from a query."""
    tokens: list[str] = []
    # Backticked code spans
    for m in re.finditer(r"`([^`]+)`", query):
        t = m.group(1).strip()
        if 3 <= len(t) <= 60 and " " not in t:
            tokens.append(t)
    # CLI flags
    for m in re.finditer(r"--[a-zA-Z0-9][a-zA-Z0-9_-]{2,}", query):
        tokens.append(m.group(0))
    # snake_case identifiers
    for m in re.finditer(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b", query):
        tokens.append(m.group(0))
    # CamelCase identifiers (at least two capitals, e.g. AsyncEngine)
    for m in re.finditer(r"\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]+\b", query):
        tokens.append(m.group(0))
    seen: set[str] = set()
    out: list[str] = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _has_giveaway(query: str) -> bool:
    low = query.lower()
    if any(g in low for g in FORBIDDEN_GIVEAWAYS):
        return True
    if re.search(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.(py|rs|go|cpp|cc|cu|h|hpp|ts|js)\b", query):
        return True
    return False


def _sample_rich_files(root: Path, seed: int, k: int = 3) -> list[tuple[str, str]]:
    proc = subprocess.run(
        ["rg", "--files", "--glob", "!tests/**", "--glob", "!test/**", "--glob", "!docs/**", "--glob", "!*.md"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=15,
    )
    code_exts = (".py", ".rs", ".go", ".cpp", ".cc", ".cu", ".h", ".hpp", ".ts", ".js")
    cands = [p for p in proc.stdout.splitlines() if p and not p.startswith(".") and p.endswith(code_exts)]
    rng = random.Random(seed)
    rng.shuffle(cands)
    picked: list[tuple[str, str]] = []
    picked_dirs: set[str] = set()
    # Prefer distinct subdirectories so cross_component_unwired pairs are genuinely distinct subsystems
    for p in cands:
        if len(picked) >= k:
            break
        parent = str(Path(p).parent)
        if len(picked) < 2 and parent in picked_dirs and len(cands) > 20:
            continue
        fp = root / p
        try:
            sz = fp.stat().st_size
            if 2000 <= sz <= 45_000:
                lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
                if len(lines) < 40:
                    continue
                # Grab up to 110 lines (offset 0 or middle for variety)
                start = 0 if len(lines) <= 130 else rng.choice([0, min(len(lines) - 110, 60)])
                snippet = "\n".join(f"{start+i+1}: {ln}" for i, ln in enumerate(lines[start : start + 110]))
                picked.append((p, snippet[:3400]))
                picked_dirs.add(parent)
        except Exception:
            continue
    return picked


def _generate_hard_for_repo(
    repo: str,
    commit_rows: list[dict[str, Any]],
    target_count: int,
    split_tag: str,
    pool: CheckoutPool,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_commit: dict[str, dict[str, Any]] = {}
    for r in commit_rows:
        by_commit.setdefault(r["base_commit"], r)
    commits = sorted(by_commit.keys())
    rng.shuffle(commits)
    chosen_commits = commits[: max(1, min(3, (target_count + 2) // 3))]

    accepted: list[dict[str, Any]] = []
    seen_queries: set[str] = set()
    client = make_client()
    slot_global = 0
    try:
        for c_idx, commit in enumerate(chosen_commits):
            if len(accepted) >= target_count:
                break
            lang = str(by_commit[commit].get("language") or "python")
            need_here = min(
                target_count - len(accepted),
                (target_count - len(accepted) + (len(chosen_commits) - c_idx) - 1) // (len(chosen_commits) - c_idx),
            )
            req_n = min(6, need_here + 2)
            lease = pool.acquire(repo, commit)
            try:
                rich_files = _sample_rich_files(lease.path, seed=seed + c_idx * 41, k=3)
                if len(rich_files) < 2:
                    continue
                files_block = "\n\n".join(f"=== FILE: {p} ===\n{sn}" for p, sn in rich_files)
                specs = []
                for k in range(req_n):
                    arch = "cross_component_unwired" if (slot_global + k) % 2 == 0 else "behavioral_absence_real_symbols"
                    st_name, st_desc = STYLES[(slot_global + k) % len(STYLES)]
                    specs.append({"slot_id": k, "archetype": arch, "style": st_name, "style_rule": st_desc})
                slot_global += req_n

                prior_note = ""
                if accepted:
                    prior_note = "\nAlready generated queries (DO NOT repeat):\n" + "\n".join(
                        f"- {a['query'][:110]}" for a in accepted[-6:]
                    )
                user_msg = (
                    f"Repository: {repo} (language: {lang}, commit: {commit[:10]})\n\n"
                    f"{files_block}\n{prior_note}\n\n"
                    f"Generate {req_n} HARD read-mandatory unanswerable queries (ZERO fake identifiers!):\n"
                    f"{json.dumps(specs, indent=2)}"
                )
                raw = _call_llm(client, GEN_HARD_SYSTEM, user_msg, temperature=0.75)
                parsed = _parse_json(raw)
                items = parsed.get("items") or []
                spec_by_id = {sp["slot_id"]: sp for sp in specs}
                file_map = {p: sn for p, sn in rich_files}

                for it in items:
                    if len(accepted) >= target_count:
                        break
                    sid = int(it.get("slot_id", -1))
                    sp = spec_by_id.get(sid) or specs[0]
                    q = str(it.get("query") or "").strip()
                    if len(q) < 24 or _has_giveaway(q):
                        continue
                    q_key = re.sub(r"\W+", " ", q.lower()).strip()
                    if q_key in seen_queries:
                        continue

                    real_syms = [str(x).strip() for x in (it.get("real_symbols_mentioned") or []) if str(x).strip()]
                    target_file = str(it.get("target_file_checked") or "").strip()
                    beh_kws = [str(x).strip() for x in (it.get("missing_behavior_keywords") or []) if str(x).strip()]
                    rationale = str(it.get("rationale") or "").strip()

                    # HARD GATE 1: EVERY code-like token in the query MUST EXIST in the repo (`rg > 0`)!
                    code_tokens = _extract_code_like_tokens(q)
                    if any(not _rg_exists_ci(lease.path, tok) for tok in code_tokens):
                        continue
                    # HARD GATE 2: At least 1 real symbol from `real_symbols_mentioned` must actually exist in repo!
                    verified_real = [sym for sym in real_syms if _rg_exists_ci(lease.path, sym)]
                    if not verified_real:
                        continue
                    if sp["archetype"] == "cross_component_unwired" and len(verified_real) < 2:
                        continue

                    # Collect actual target file content + repo-wide rg hits on missing behavior keywords for strict audit
                    tf_text = ""
                    if target_file and (lease.path / target_file).is_file():
                        tf_text = (lease.path / target_file).read_text(encoding="utf-8", errors="replace")[:7000]
                    elif target_file in file_map:
                        tf_text = file_map[target_file]
                    else:
                        tf_text = "\n\n".join(f"--- {p} ---\n{sn[:2000]}" for p, sn in rich_files[:2])

                    kw_hits: dict[str, list[str]] = {}
                    for kw in beh_kws[:3]:
                        h = _rg_hits(lease.path, kw, max_hits=5)
                        if h:
                            kw_hits[kw] = h
                    # For cross_component_unwired, also check if real_syms[0] appears inside target_file!
                    cross_hits = _rg_hits(lease.path, verified_real[0], max_hits=4, path=target_file) if (
                        sp["archetype"] == "cross_component_unwired" and target_file and (lease.path / target_file).is_file()
                    ) else []
                    if cross_hits:
                        # Symbol A IS referenced in File 2 -> reject!
                        continue

                    audit_user = (
                        f"Repo: {repo}\nArchetype: {sp['archetype']}\nQuery: {q}\n"
                        f"Real symbols verified present in repo: {verified_real}\n"
                        f"Claimed absence rationale: {rationale}\n\n"
                        f"Target file ({target_file}) contents:\n{tf_text[:5500]}\n\n"
                        f"Repo-wide rg matches on behavior keywords:\n{json.dumps(kw_hits, indent=2)[:2000]}"
                    )
                    try:
                        a_raw = _call_llm(client, AUDIT_HARD_SYSTEM, audit_user, temperature=0.0, max_tokens=220)
                        a_obj = _parse_json(a_raw)
                        if not bool(a_obj.get("truly_unanswerable")):
                            continue
                        verify_reason = str(a_obj.get("reason") or "Audited absent in target file")
                    except Exception:
                        continue

                    seen_queries.add(q_key)
                    tid_hash = hashlib.sha1(f"hard:{split_tag}:{repo}:{commit}:{q}".encode()).hexdigest()[:10]
                    accepted.append(
                        {
                            "task_id": f"unans_hard_{split_tag}_{tid_hash}",
                            "repo": repo,
                            "base_commit": commit,
                            "language": lang,
                            "query_type": "unanswerable_hard_semantic",
                            "archetype": sp["archetype"],
                            "query_style": sp["style"],
                            "query": q,
                            "real_symbols_mentioned": verified_real,
                            "code_tokens_all_exist": True,
                            "target_file_checked": target_file,
                            "rationale": rationale,
                            "verify_reason": verify_reason,
                            "gt_files": [],
                            "gt_spans": [],
                            "neutral_files": [],
                        }
                    )
            finally:
                lease.release()
    finally:
        client.close()
    return accepted


def run_split(
    split_name: str,
    src_parquet: Path,
    out_jsonl: Path,
    per_repo: int,
    max_total: int,
    repos_dir: Path,
    pool_dir: Path,
    concurrency: int,
    seed: int,
) -> list[dict[str, Any]]:
    t = pq.read_table(src_parquet, columns=["repo", "base_commit", "language"])
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in t.to_pylist():
        by_repo[row["repo"]].append(row)

    existing: list[dict[str, Any]] = []
    done_by_repo: dict[str, int] = Counter()
    if out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                existing.append(obj)
                done_by_repo[obj["repo"]] += 1

    repos = sorted(by_repo.keys())
    todo = [(r, max(0, per_repo - done_by_repo[r])) for r in repos if done_by_repo[r] < per_repo]
    print(f"[hard-{split_name}] {len(repos)} repos, existing={len(existing)}, todo_repos={len(todo)}")
    if not todo:
        return existing[:max_total] if max_total > 0 else existing

    pool = CheckoutPool(repos_dir=repos_dir, mount_dir=pool_dir, max_entries=max(16, concurrency * 2))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    all_rows = list(existing)
    t0 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {
            ex.submit(
                _generate_hard_for_repo,
                repo,
                by_repo[repo],
                need,
                split_name,
                pool,
                seed + idx * 733,
            ): repo
            for idx, (repo, need) in enumerate(todo)
        }
        for fut in as_completed(futs):
            repo = futs[fut]
            try:
                rows = fut.result()
                with lock:
                    with out_jsonl.open("a", encoding="utf-8") as fh:
                        for row in rows:
                            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    all_rows.extend(rows)
                    print(
                        f"  [hard-{split_name}] {repo}: +{len(rows)} verified (total={len(all_rows)}, elapsed={time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
            except Exception as exc:
                print(f"  [hard-{split_name}] ERROR on {repo}: {exc}", flush=True)

    if max_total > 0 and len(all_rows) > max_total:
        all_rows = all_rows[:max_total]
        with out_jsonl.open("w", encoding="utf-8") as fh:
            for row in all_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[hard-{split_name}] DONE: {len(all_rows)} verified zero-fake-symbol tasks -> {out_jsonl} "
        f"| archetypes={dict(Counter(r['archetype'] for r in all_rows))}"
    )
    return all_rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-per-repo", type=int, default=5, help="5 * 36 = 180 hard train tasks")
    p.add_argument("--test-per-repo", type=int, default=6, help="6 * 6 -> trim to 32 hard unseen test tasks")
    p.add_argument("--test-max", type=int, default=32)
    p.add_argument("--repos-dir", type=Path, default=Path("data/repos"))
    p.add_argument("--pool-dir", type=Path, default=Path("/tmp/mle_grep_hard_unans_pool"))
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--seed", type=int, default=4096)
    args = p.parse_args()

    run_split(
        split_name="test",
        src_parquet=Path("data/dataset/test.parquet"),
        out_jsonl=Path("data/unanswerable/l3_test.jsonl"),
        per_repo=args.test_per_repo,
        max_total=args.test_max,
        repos_dir=args.repos_dir,
        pool_dir=args.pool_dir,
        concurrency=min(6, args.concurrency),
        seed=args.seed + 10000,
    )
    run_split(
        split_name="train",
        src_parquet=Path("data/dataset/train.parquet"),
        out_jsonl=Path("data/unanswerable/l3_train.jsonl"),
        per_repo=args.train_per_repo,
        max_total=0,
        repos_dir=args.repos_dir,
        pool_dir=args.pool_dir,
        concurrency=args.concurrency,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

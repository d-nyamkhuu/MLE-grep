#!/usr/bin/env python3
"""Generate L4a (Temporal Real PR), L4b (Stub/TODO Grep Trap), L4c (Multi-File Call-Chain Gap),
and L5 (Compound Partial: 1 Real + 1 Absent) tasks for training and the held-out test.

All tasks are grounded in real bare-repo checkouts and programmatically verified so that
simple 1-grep or single-file heuristics FAIL — the model must genuinely read and connect
multiple modules to determine absence or partial completeness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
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
from mle_grep_env.utils import extract_json_object, normalize_rel_path, repo_slug

MODEL = "gpt-6.2-sol"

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
    "notimplementederror",
    "todo",
)

STYLES = [
    ("symptom_debug", "Engineer debugging an issue in 2-3 crisp sentences."),
    ("arch_how", "Architecture question ('How/where does X work across Y?') in 1-2 sentences."),
    ("terse_ide", "Short blunt lowercase IDE/Slack search query (10-22 words)."),
    ("noisy_casual", "Rough telegraphic dev note (12-26 words) with casual shorthand."),
    ("feature_plan", "Engineer scoping a change asking where wiring lives (1-2 sentences)."),
    ("agent_handoff", "Direct imperative search instruction from parent coding agent (1-2 sentences)."),
]


_parse_json = extract_json_object


def _call_llm(client: OpenAI, system: str, user: str, temperature: float = 0.7, max_tokens: int = 2000) -> str:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return str(chat(client, MODEL, msgs, temperature=temperature, max_tokens=max_tokens).get("content") or "")


def _rg_count(root: Path, token: str) -> int:
    if not token or len(token) < 3:
        return 0
    try:
        proc = subprocess.run(
            ["rg", "-c", "-i", "-F", token],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=6,
        )
        if proc.returncode != 0:
            return 0
        return sum(int(ln.rsplit(":", 1)[-1]) for ln in proc.stdout.splitlines() if ":" in ln)
    except Exception:
        return 0


def _extract_code_tokens(query: str) -> list[str]:
    toks: list[str] = []
    for m in re.finditer(r"`([^`]+)`", query):
        t = m.group(1).strip()
        if 3 <= len(t) <= 60 and " " not in t:
            toks.append(t)
    for m in re.finditer(r"--[a-zA-Z0-9][a-zA-Z0-9_-]{2,}", query):
        toks.append(m.group(0))
    for m in re.finditer(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b", query):
        toks.append(m.group(0))
    for m in re.finditer(r"\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]+\b", query):
        toks.append(m.group(0))
    return list(dict.fromkeys(toks))


def _has_giveaway(query: str) -> bool:
    low = query.lower()
    if any(g in low for g in FORBIDDEN_GIVEAWAYS):
        return True
    if re.search(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.(py|rs|go|cpp|cc|cu|h|hpp|ts|js)\b", query):
        return True
    return False


# ===========================================================================
# L4a: Temporal / Future-Commit Real PR Queries Evaluated at Earlier Commits
# ===========================================================================
def mine_temporal_real_prs(
    src_parquet: Path,
    repos_dir: Path,
    pool: CheckoutPool,
    max_per_repo: int,
    split_tag: str,
    seed: int = 101,
) -> list[dict[str, Any]]:
    """Find REAL answerable PR queries whose entire gt_files did NOT exist at an earlier commit in the same repo!"""
    cols = ["task_id", "repo", "base_commit", "language", "gt_files", "query", "query_arch_how", "query_terse_ide", "query_symptom_debug"]
    t = pq.read_table(src_parquet)
    avail = set(t.column_names)
    use_cols = [c for c in cols if c in avail]
    rows = pq.read_table(src_parquet, columns=use_cols).to_pylist()

    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_repo[r["repo"]].append(r)

    rng = random.Random(seed)
    results: list[dict[str, Any]] = []
    client = make_client()
    audit_sys = (
        "You are a git history auditor. Given a real developer code-search query from a LATER commit "
        "whose target files did NOT exist yet at an EARLIER commit, plus ripgrep matches from the earlier commit "
        "for the query's key terms, verify whether the requested feature/module genuinely did NOT exist yet at the earlier commit. "
        'Return ONLY JSON: {"truly_unanswerable": true/false, "reason": "1 sentence"}'
    )

    try:
        for repo in sorted(by_repo.keys()):
            rlist = by_repo[repo]
            bare = repos_dir / f"{repo_slug(repo)}.git"
            if not bare.exists():
                continue
            # Get commit timestamps for unique base_commits in this repo
            uniq_commits = list({r["base_commit"] for r in rlist if r.get("base_commit")})
            if len(uniq_commits) < 2:
                continue
            commit_ts: dict[str, int] = {}
            for cm in uniq_commits[:80]:
                p = subprocess.run(
                    ["git", "--git-dir", str(bare), "show", "-s", "--format=%ct", cm],
                    capture_output=True, text=True, timeout=5,
                )
                if p.returncode == 0 and p.stdout.strip().isdigit():
                    commit_ts[cm] = int(p.stdout.strip())
            if len(commit_ts) < 2:
                continue
            ordered = sorted(commit_ts.items(), key=lambda x: x[1])
            earliest_commit, earliest_ts = ordered[0]
            # Candidate late PRs at least 60 days newer than earliest_commit
            late_rows = [
                r for r in rlist
                if r["base_commit"] in commit_ts
                and commit_ts[r["base_commit"]] - earliest_ts >= 60 * 86400
                and r.get("gt_files")
            ]
            if not late_rows:
                continue
            rng.shuffle(late_rows)

            # Check which gt_files are completely absent at earliest_commit via `git ls-tree`
            ls_proc = subprocess.run(
                ["git", "--git-dir", str(bare), "ls-tree", "-r", "--name-only", earliest_commit],
                capture_output=True, text=True, timeout=15,
            )
            if ls_proc.returncode != 0:
                continue
            early_files = set(ls_proc.stdout.splitlines())

            cands = []
            for r in late_rows:
                gtfs = [p for f in (r.get("gt_files") or []) if (p := normalize_rel_path(f))]
                if not gtfs:
                    continue
                # ALL gt_files must be completely absent at earliest_commit!
                if all(f not in early_files for f in gtfs):
                    # Also ensure no basename collision (same filename moved/renamed)
                    early_basenames = {Path(f).name for f in early_files}
                    if all(Path(f).name not in early_basenames for f in gtfs):
                        cands.append(r)
                if len(cands) >= max_per_repo * 3:
                    break

            if not cands:
                continue

            lease = pool.acquire(repo, earliest_commit)
            added_repo = 0
            try:
                for r in cands:
                    if added_repo >= max_per_repo:
                        break
                    # Pick a clean natural query variant
                    q_choices = [
                        (c, str(r.get(c) or "").strip())
                        for c in ("query_arch_how", "query_terse_ide", "query_symptom_debug", "query")
                        if str(r.get(c) or "").strip()
                    ]
                    if not q_choices:
                        continue
                    q_col, q_text = rng.choice(q_choices)
                    if len(q_text) < 25 or _has_giveaway(q_text):
                        continue
                    # Check key code tokens in query against earliest_commit
                    toks = _extract_code_tokens(q_text)
                    hit_map = {}
                    for tk in toks[:5]:
                        cnt = _rg_count(lease.path, tk)
                        if cnt > 0:
                            hit_map[tk] = cnt
                    # Verify with LLM that the feature really didn't exist at earliest_commit
                    u_msg = (
                        f"Repo: {repo}\nOriginal later commit: {r['base_commit'][:10]} (missing gt_files at earlier commit: {r['gt_files']})\n"
                        f"Earlier commit checked out: {earliest_commit[:10]}\n"
                        f"Real PR Query: {q_text}\n"
                        f"Ripgrep match counts at earlier commit for tokens in query: {json.dumps(hit_map)}"
                    )
                    try:
                        a_obj = _parse_json(_call_llm(client, audit_sys, u_msg, temperature=0.0, max_tokens=200))
                        if not bool(a_obj.get("truly_unanswerable")):
                            continue
                        reason = str(a_obj.get("reason") or "Temporal absence verified")
                    except Exception:
                        continue

                    h = hashlib.sha1(f"temp:{split_tag}:{repo}:{earliest_commit}:{q_text}".encode()).hexdigest()[:10]
                    results.append(
                        {
                            "task_id": f"unans_l4a_temporal_{split_tag}_{h}",
                            "repo": repo,
                            "base_commit": earliest_commit,
                            "language": str(r.get("language") or "python"),
                            "query_type": "unanswerable_l4a_temporal",
                            "archetype": "temporal_future_pr",
                            "query_style": q_col.replace("query_", "") if q_col != "query" else "real_pr",
                            "query": q_text,
                            "source_future_commit": r["base_commit"],
                            "missing_future_gt_files": list(r["gt_files"]),
                            "verify_reason": reason,
                            "gt_files": [],
                            "gt_spans": [],
                            "neutral_files": [],
                        }
                    )
                    added_repo += 1
            finally:
                lease.release()
    finally:
        client.close()
    print(f"[L4a-temporal-{split_tag}] Mined {len(results)} verified real-PR temporal unanswerables")
    return results


# ===========================================================================
# L4b (Stub/TODO Grep Trap) + L4c (Multi-File Call-Chain Propagation Gap)
# ===========================================================================
GEN_L4B_STUB_SYS = """\
You create VERY HARD code-search queries grounded in REAL `NotImplementedError` / `unimplemented!()` / `todo!()` / `# TODO` stubs in a repository.
A naive search agent greps the symbol, gets an exact hit on the stub/base method, and submits it with high confidence — FAILING because the feature is actually unimplemented!
Given a real stub snippet (file + surrounding 40 lines), write 1 authentic developer query asking where that exact unimplemented behavior/method is implemented.
Return ONLY JSON:
{
  "valid_stub": true,
  "query": "...",
  "stub_symbol": "RealClassOrMethodName",
  "rationale": "1 sentence explaining why this is a real unimplemented stub (not a normal abstract interface with concrete subclasses elsewhere)."
}
STRICT RULES:
- If the snippet is just a normal abstract base class method whose concrete subclasses DO implement it elsewhere in the repo, set `"valid_stub": false`! Only use genuine unimplemented modes/branches/TODOs/stubs (e.g. `if mode == 'X': raise NotImplementedError(...)`, `// TODO: support Y`, `unimplemented!("Z not supported yet")`).
- NEVER mention file paths, `NotImplementedError`, `TODO`, or giveaway phrases in `query`!
- Only use real symbol names from the snippet.
"""

GEN_L4C_MULTIFILE_SYS = """\
You generate VERY HARD, MULTI-FILE CODE-COMPREHENSION UNANSWERABLE queries.
You are given 2-3 CONNECTED production source files from the same commit (File A imports/calls or configures File B, or File B delegates to File C).
Your job: read ALL provided files together and identify a concrete **cross-module gap, unpropagated option/flag, or unhandled multi-file interaction** that CANNOT be detected by a simple 1-grep OR by reading just 1 file in isolation — the agent must inspect BOTH/ALL connected modules to realize the requested propagation or cross-module behavior does NOT happen!

Return ONLY valid JSON:
{
  "items": [
    {
      "slot_id": 0,
      "query": "...",
      "real_symbols_mentioned": ["RealSymFromFileA", "RealSymFromFileB"],
      "files_required_to_verify": ["path/fileA.py", "path/fileB.py"],
      "rationale": "1-2 sentences explaining what File A does, what File B does, and why reading BOTH proves the asked wiring/behavior is absent."
    }
  ]
}

STRICT RULES:
1. ZERO FAKE IDENTIFIERS! Every single symbol, parameter, flag, or class name in `query` MUST exist verbatim in the provided files (`rg > 0` across the repo!).
2. NEVER mention file paths (`foo/bar.py`) inside `query`.
3. NEVER use giveaway phrases ("does it exist", "if implemented", "not implemented", "check if", "whether").
4. Make the query require understanding the relationship across BOTH files (e.g., an option/state defined in File A that File B drops/ignores or fails to propagate into File C; or a cross-module invariant neither File A nor File B enforces).
"""

AUDIT_MULTIFILE_SYS = """\
You are a strict multi-file code auditor.
Given a code-search query, the connected source files, and repo-wide grep hit counts, judge whether:
(a) the asked cross-module behavior / stub implementation is TRULY ABSENT at this commit, AND
(b) it genuinely requires reading the code (not just an abstract base method that IS implemented in subclasses).
Return ONLY valid JSON: {"truly_unanswerable": true/false, "reason": "1 concise sentence"}
"""


def _find_connected_file_groups(root: Path, seed: int, max_groups: int = 3) -> list[list[tuple[str, str]]]:
    """Discover real 2-to-3 file connected clusters via import/symbol references."""
    proc = subprocess.run(
        ["rg", "--files", "--glob", "!tests/**", "--glob", "!test/**", "--glob", "!docs/**", "--glob", "!*.md"],
        cwd=str(root),
        capture_output=True, text=True, timeout=15,
    )
    exts = (".py", ".rs", ".go", ".cpp", ".cc", ".h", ".hpp", ".ts")
    files = [p for p in proc.stdout.splitlines() if p and not p.startswith(".") and p.endswith(exts)]
    rng = random.Random(seed)
    rng.shuffle(files)

    # Group files by subdirectory (siblings in the same package/module naturally interact!)
    by_dir: dict[str, list[str]] = defaultdict(list)
    for f in files:
        by_dir[str(Path(f).parent)].append(f)

    # Filter dirs with >=2 reasonably sized source files
    groups: list[list[tuple[str, str]]] = []
    dirs = [d for d, flist in by_dir.items() if len(flist) >= 2]
    rng.shuffle(dirs)
    for d in dirs:
        if len(groups) >= max_groups:
            break
        flist = list(by_dir[d])
        rng.shuffle(flist)
        loaded: list[tuple[str, str]] = []
        for fp_rel in flist:
            if len(loaded) >= 3:
                break
            fp = root / fp_rel
            try:
                sz = fp.stat().st_size
                if 2000 <= sz <= 35_000:
                    lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
                    if len(lines) < 40:
                        continue
                    # Read up to 110 lines
                    sn = "\n".join(f"{i+1}: {ln}" for i, ln in enumerate(lines[:110]))
                    loaded.append((fp_rel, sn[:3200]))
            except Exception:
                continue
        if len(loaded) >= 2:
            groups.append(loaded)
    return groups


def _find_stub_candidates(root: Path, seed: int, max_cands: int = 5) -> list[tuple[str, int, str]]:
    """Mine real NotImplementedError / unimplemented!() / TODO branches in production files."""
    proc = subprocess.run(
        [
            "rg", "--no-heading", "--line-number", "--with-filename",
            "--glob", "!tests/**", "--glob", "!test/**", "--glob", "!docs/**",
            r"(raise NotImplementedError\(.+\)|unimplemented!\(.+\)|todo!\(.+\)|TODO\([^)]*\): .{15,}|# TODO: .{20,})",
        ],
        cwd=str(root),
        capture_output=True, text=True, timeout=15,
    )
    if proc.returncode != 0:
        return []
    hits = [ln for ln in proc.stdout.splitlines() if ":" in ln]
    rng = random.Random(seed)
    rng.shuffle(hits)
    out: list[tuple[str, int, str]] = []
    seen_files: set[str] = set()
    for h in hits:
        if len(out) >= max_cands:
            break
        parts = h.split(":", 2)
        if len(parts) < 3 or not parts[1].isdigit():
            continue
        frel, lno = parts[0], int(parts[1])
        if frel in seen_files:
            continue
        fp = root / frel
        if not fp.is_file():
            continue
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
            s = max(0, lno - 20)
            e = min(len(lines), lno + 20)
            ctx = "\n".join(f"{i+1}: {lines[i]}" for i in range(s, e))
            out.append((frel, lno, ctx[:2400]))
            seen_files.add(frel)
        except Exception:
            continue
    return out


def _gen_l4b_l4c_for_repo(
    repo: str,
    commit_rows: list[dict[str, Any]],
    n_stub: int,
    n_multifile: int,
    split_tag: str,
    pool: CheckoutPool,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_commit = {r["base_commit"]: r for r in commit_rows if r.get("base_commit")}
    commits = sorted(by_commit.keys())
    rng.shuffle(commits)
    commit = commits[0]
    lang = str(by_commit[commit].get("language") or "python")

    out: list[dict[str, Any]] = []
    client = make_client()
    lease = pool.acquire(repo, commit)
    try:
        # --- L4b: Stub / TODO grep traps ---
        if n_stub > 0:
            stubs = _find_stub_candidates(lease.path, seed=seed + 7, max_cands=n_stub + 3)
            got_stub = 0
            for idx, (frel, lno, ctx) in enumerate(stubs):
                if got_stub >= n_stub:
                    break
                st_name, st_desc = STYLES[idx % len(STYLES)]
                u_msg = (
                    f"Repository: {repo} ({lang})\nFile: {frel} (around line {lno})\n"
                    f"Style: {st_name} — {st_desc}\n\nSnippet:\n{ctx}"
                )
                try:
                    obj = _parse_json(_call_llm(client, GEN_L4B_STUB_SYS, u_msg, temperature=0.6, max_tokens=500))
                except Exception:
                    continue
                if not obj.get("valid_stub"):
                    continue
                q = str(obj.get("query") or "").strip()
                sym = str(obj.get("stub_symbol") or "").strip()
                if len(q) < 22 or _has_giveaway(q):
                    continue
                code_toks = _extract_code_tokens(q)
                if any(_rg_count(lease.path, tk) == 0 for tk in code_toks):
                    continue
                # Audit that concrete implementation doesn't exist elsewhere in repo
                sym_hits = _rg_count(lease.path, sym) if sym else 0
                a_msg = (
                    f"Repo: {repo}\nQuery: {q}\nStub file: {frel}:{lno}\n"
                    f"Claimed stub rationale: {obj.get('rationale')}\n"
                    f"Repo-wide grep count for `{sym}`: {sym_hits}\nSnippet:\n{ctx}"
                )
                try:
                    aud = _parse_json(_call_llm(client, AUDIT_MULTIFILE_SYS, a_msg, temperature=0.0, max_tokens=200))
                    if not aud.get("truly_unanswerable"):
                        continue
                except Exception:
                    continue
                h = hashlib.sha1(f"l4b:{split_tag}:{repo}:{commit}:{q}".encode()).hexdigest()[:10]
                out.append(
                    {
                        "task_id": f"unans_l4b_stub_{split_tag}_{h}",
                        "repo": repo,
                        "base_commit": commit,
                        "language": lang,
                        "query_type": "unanswerable_l4b_stub",
                        "archetype": "stub_todo_trap",
                        "query_style": st_name,
                        "query": q,
                        "real_symbols_mentioned": [sym] if sym else code_toks,
                        "stub_location": f"{frel}:{lno}",
                        "verify_reason": str(aud.get("reason") or "Verified unimplemented stub"),
                        "gt_files": [],
                        "gt_spans": [],
                        "neutral_files": [],
                    }
                )
                got_stub += 1

        # --- L4c: Multi-File Call-Chain / Cross-Module Gap ---
        if n_multifile > 0:
            groups = _find_connected_file_groups(lease.path, seed=seed + 19, max_groups=2)
            got_mf = 0
            for g_idx, grp in enumerate(groups):
                if got_mf >= n_multifile:
                    break
                need = min(3, n_multifile - got_mf + 1)
                files_block = "\n\n".join(f"=== FILE: {p} ===\n{sn}" for p, sn in grp)
                specs = []
                for k in range(need):
                    st_name, st_desc = STYLES[(g_idx * 3 + k) % len(STYLES)]
                    specs.append({"slot_id": k, "style": st_name, "style_rule": st_desc})
                u_msg = (
                    f"Repository: {repo} ({lang}, commit {commit[:10]})\n\n"
                    f"{files_block}\n\n"
                    f"Generate {need} multi-file code-comprehension unanswerable queries (ZERO fake symbols!):\n"
                    f"{json.dumps(specs, indent=2)}"
                )
                try:
                    parsed = _parse_json(_call_llm(client, GEN_L4C_MULTIFILE_SYS, u_msg, temperature=0.75, max_tokens=2000))
                except Exception:
                    continue
                for it in parsed.get("items") or []:
                    if got_mf >= n_multifile:
                        break
                    sid = int(it.get("slot_id", 0))
                    st_name = specs[sid]["style"] if 0 <= sid < len(specs) else "arch_how"
                    q = str(it.get("query") or "").strip()
                    if len(q) < 25 or _has_giveaway(q):
                        continue
                    code_toks = _extract_code_tokens(q)
                    if any(_rg_count(lease.path, tk) == 0 for tk in code_toks):
                        continue
                    real_syms = [str(x).strip() for x in (it.get("real_symbols_mentioned") or []) if str(x).strip()]
                    sym_counts = {s: _rg_count(lease.path, s) for s in real_syms[:5]}
                    if sum(1 for c in sym_counts.values() if c > 0) < 2:
                        continue
                    # Audit across all files in group
                    a_msg = (
                        f"Repo: {repo}\nQuery: {q}\nRationale: {it.get('rationale')}\n"
                        f"Repo-wide rg hit counts for real symbols: {json.dumps(sym_counts)}\n\n"
                        f"{files_block[:7000]}"
                    )
                    try:
                        aud = _parse_json(_call_llm(client, AUDIT_MULTIFILE_SYS, a_msg, temperature=0.0, max_tokens=220))
                        if not aud.get("truly_unanswerable"):
                            continue
                    except Exception:
                        continue
                    h = hashlib.sha1(f"l4c:{split_tag}:{repo}:{commit}:{q}".encode()).hexdigest()[:10]
                    out.append(
                        {
                            "task_id": f"unans_l4c_multifile_{split_tag}_{h}",
                            "repo": repo,
                            "base_commit": commit,
                            "language": lang,
                            "query_type": "unanswerable_l4c_multifile",
                            "archetype": "multifile_callchain_gap",
                            "query_style": st_name,
                            "query": q,
                            "real_symbols_mentioned": [s for s, c in sym_counts.items() if c > 0],
                            "symbol_rg_counts": sym_counts,
                            "files_required": [p for p, _ in grp],
                            "verify_reason": str(aud.get("reason") or "Verified multi-file absence"),
                            "gt_files": [],
                            "gt_spans": [],
                            "neutral_files": [],
                        }
                    )
                    got_mf += 1
    finally:
        lease.release()
        client.close()
    return out


# ===========================================================================
# L5: Compound Partial Tasks (1 Real Answerable + 1 Verified Absent -> c* = 0.50!)
# ===========================================================================
WEAVE_L5_SYS = """\
Combine two repository code-search requests for the SAME repository into ONE seamless, natural developer/agent query asking for BOTH parts together (without labeling which exists or doesn't exist, and without mentioning file paths).
Return ONLY valid JSON: {"query": "..."}
Keep it concise (2-3 sentences max) and completely natural.
"""


def build_l5_compound_partial(
    ans_parquet: Path,
    unans_rows: list[dict[str, Any]],
    target_n: int,
    split_tag: str,
    concurrency: int = 8,
    seed: int = 777,
) -> list[dict[str, Any]]:
    """Pair real answerable tasks with verified unanswerables from the EXACT same (repo, base_commit)."""
    t = pq.read_table(ans_parquet)
    ans_rows = t.to_pylist()
    ans_by_rc: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in ans_rows:
        if r.get("gt_files") and r.get("gt_spans"):
            ans_by_rc[(r["repo"], r["base_commit"])].append(r)

    rng = random.Random(seed)
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    unans_shuf = list(unans_rows)
    rng.shuffle(unans_shuf)
    used_ans: set[str] = set()
    for u in unans_shuf:
        if len(pairs) >= target_n:
            break
        cands = [a for a in ans_by_rc.get((u["repo"], u["base_commit"]), []) if a["task_id"] not in used_ans]
        if not cands:
            continue
        a = rng.choice(cands)
        used_ans.add(a["task_id"])
        pairs.append((a, u))

    print(f"[L5-compound-{split_tag}] Weaving {len(pairs)} compound partial tasks (1 real + 1 absent, same commit)...")

    def _weave_one(pair: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any] | None:
        a, u = pair
        q_a = str(a.get("query_arch_how") or a.get("query_terse_ide") or a.get("query") or "").strip()
        q_u = str(u.get("query") or "").strip()
        if not q_a or not q_u:
            return None
        client = make_client()
        try:
            u_msg = f"Repository: {a['repo']}\nPart 1: {q_a}\nPart 2: {q_u}"
            obj = _parse_json(_call_llm(client, WEAVE_L5_SYS, u_msg, temperature=0.5, max_tokens=400))
            q_comb = str(obj.get("query") or "").strip()
            if len(q_comb) < 30 or _has_giveaway(q_comb):
                return None
            h = hashlib.sha1(f"l5:{split_tag}:{a['task_id']}:{u['task_id']}".encode()).hexdigest()[:10]
            return {
                "task_id": f"partial_l5_{split_tag}_{h}",
                "repo": a["repo"],
                "base_commit": a["base_commit"],
                "language": str(a.get("language") or "python"),
                "query_type": "compound_partial_l5",
                "archetype": f"compound_real_plus_{u.get('archetype', 'unans')}",
                "query_style": "compound_partial",
                "query": q_comb,
                "real_part_query": q_a,
                "absent_part_query": q_u,
                "gt_files": list(a["gt_files"]),
                "gt_spans": list(a["gt_spans"]),
                "neutral_files": list(a.get("neutral_files") or []),
                "completeness_cap": 0.5,
            }
        except Exception:
            return None
        finally:
            client.close()

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        for res in ex.map(_weave_one, pairs):
            if res is not None:
                results.append(res)
    print(f"[L5-compound-{split_tag}] Built {len(results)} verified compound partial tasks (completeness_cap=0.5)")
    return results


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repos-dir", type=Path, default=Path("data/repos"))
    p.add_argument("--pool-dir", type=Path, default=Path("/tmp/mle_grep_deep_gen_pool"))
    p.add_argument("--concurrency", type=int, default=8)
    args = p.parse_args()

    pool = CheckoutPool(repos_dir=args.repos_dir, mount_dir=args.pool_dir, max_entries=24)

    for split_tag, src_pq, n_temp_repo, n_stub_repo, n_mf_repo, n_l5, prev_hard in [
        (
            "test",
            Path("data/dataset/test.parquet"),
            2, 2, 3, 24,
            Path("data/unanswerable/l3_test.jsonl"),
        ),
        (
            "train",
            Path("data/dataset/train.parquet"),
            2, 2, 3, 140,
            Path("data/unanswerable/l3_train.jsonl"),
        ),
    ]:
        t0 = time.perf_counter()
        # 1. L4a Temporal Real PRs
        l4a = mine_temporal_real_prs(src_pq, args.repos_dir, pool, max_per_repo=n_temp_repo, split_tag=split_tag)

        # 2. L4b Stub/TODO traps + L4c Multi-File Call-Chain Gaps (concurrent across repos)
        t_rows = pq.read_table(src_pq, columns=["repo", "base_commit", "language"]).to_pylist()
        by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in t_rows:
            by_repo[r["repo"]].append(r)

        l4bc: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = {
                ex.submit(_gen_l4b_l4c_for_repo, repo, rlist, n_stub_repo, n_mf_repo, split_tag, pool, 9000 + i * 37): repo
                for i, (repo, rlist) in enumerate(sorted(by_repo.items()))
            }
            for fut in as_completed(futs):
                repo = futs[fut]
                try:
                    got = fut.result()
                    l4bc.extend(got)
                    print(f"  [L4bc-{split_tag}] {repo}: +{len(got)} (total={len(l4bc)}, {time.perf_counter()-t0:.1f}s)", flush=True)
                except Exception as exc:
                    print(f"  [L4bc-{split_tag}] ERR {repo}: {exc}", flush=True)

        deep_unans = l4a + l4bc
        _write_jsonl(Path(f"data/unanswerable/l4_{split_tag}.jsonl"), deep_unans)
        print(
            f"[L4-{split_tag}] Saved {len(deep_unans)} L4 tasks | archetypes={dict(Counter(r['archetype'] for r in deep_unans))}"
        )

        # 3. L5 Compound Partial (1 real + 1 absent from L3 + L4b + L4c on exact same commit!)
        unans_pool = list(l4bc)
        if prev_hard.exists():
            unans_pool.extend(json.loads(l) for l in prev_hard.read_text().splitlines() if l.strip())
        l5 = build_l5_compound_partial(src_pq, unans_pool, target_n=n_l5, split_tag=split_tag, concurrency=args.concurrency)
        _write_jsonl(Path(f"data/unanswerable/l5_partial_{split_tag}.jsonl"), l5)


if __name__ == "__main__":
    main()

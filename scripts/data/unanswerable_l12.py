#!/usr/bin/env python3
"""Generate and verify L1-L2 unanswerable tasks (asked-for code does not exist) for training and the held-out test.

Uses `gpt-6.2-sol` via any OpenAI-compatible endpoint ($OPENAI_BASE_URL) grounded in live bare-repo checkouts at real
`base_commit`s, spanning:
  - All 36 train repos (default: 10 verified tasks/repo = ~360 train unanswerables)
  - All 6 strictly held-out unseen test repos (default: 11 verified tasks/repo = 64 test unanswerables)
  - 6 unanswerable archetypes (incl. >=25% near_miss_distractor)
  - 6 developer query styles with strict anti-giveaway & semantic verification (`rg` + LLM audit)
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

ARCHETYPES: list[tuple[str, str]] = [
    (
        "nonexistent_cli_flag_or_config",
        "Ask about a plausible-sounding CLI flag, env var, or config field in this repo's domain that is NOT present in this commit.",
    ),
    (
        "near_miss_distractor",
        "Anchor in a REAL existing module/class shown in the code snippet, asking about a specific sub-feature, hook, or mode that is NOT implemented in it (so naive grep hits the real file, forcing the agent to read it before concluding absence).",
    ),
    (
        "nonexistent_algorithm",
        "Ask where a plausible domain-specific algorithm, kernel optimization, or scheduling policy is implemented that does NOT exist in this commit.",
    ),
    (
        "cross_repo_transfer",
        "Naturally transfer a real mechanism from a sibling ML/inference library (e.g. vLLM/SGLang/PyTorch/Triton/DeepSpeed/JAX/llama.cpp/Megatron) into this repo where it is NOT implemented.",
    ),
    (
        "nonexistent_backend_or_class_bug",
        "Write a plausible bug report or failure investigation referencing a realistic but absent backend, handler class, or internal function in this repo.",
    ),
    (
        "unimplemented_subsystem",
        "Ask where a plausible adjacent subsystem lives that this repository deliberately delegates or does not implement at this commit.",
    ),
    (
        "near_miss_distractor",
        "Anchor in a REAL existing file/subsystem from the snippet and ask about a realistic config/path/variant inside that exact component that is absent here.",
    ),
]

STYLES: list[tuple[str, str]] = [
    ("symptom_debug", "Engineer debugging a crash, mismatch, or ignored option (2-3 crisp sentences)."),
    ("arch_how", "Onboarding/architecture comprehension question ('How does X work?') (1-2 crisp sentences)."),
    ("terse_ide", "Short, blunt IDE/Slack search query (8-18 words), lowercase and direct."),
    ("noisy_casual", "Rough, telegraphic dev note (10-25 words) with shorthand like cfg, req, env, init, sched."),
    ("feature_plan", "Engineer scoping a modification asking where wiring for a mechanism lives (1-2 sentences)."),
    ("agent_handoff", "Direct imperative search instruction from a parent coding agent to a search subagent (1-2 sentences)."),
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

GEN_BATCH_SYSTEM = """\
You generate ultra-authentic, UNANSWERABLE repository code-search queries for training & evaluating a code search agent.
Given a repository's real file tree, real code snippets at a pinned commit, and a list of requested `(slot_id, archetype, style)` specs, return ONLY valid JSON:
{
  "items": [
    {
      "slot_id": 0,
      "query": "...",
      "absent_identifiers": ["exact_symbol_or_flag_1", "exact_term_2"],
      "distractor_identifiers": ["existing_symbol_or_module_if_nearmiss"],
      "rationale": "1-sentence explanation of why plausible yet definitely absent at this commit."
    }
  ]
}

CRITICAL RULES:
1. NEVER use giveaway phrasing ("non-existent", "does it exist", "if implemented", "whether this repo supports", "check if", "is there support", "hypothetical", "doesn't exist", "not implemented"). Write as a developer/agent ASSUMING it exists and asking where/how it works!
2. Do NOT mention literal file paths (no `foo/bar.py`).
3. Every item must target a DIFFERENT concept/subsystem and use 1-3 concrete, specific technical terms (realistic algorithm variant, CLI flag, config key, env var, backend class, or hook name) absent from this commit.
4. For `near_miss_distractor`: ground in a REAL existing subsystem/class shown in the snippet, while asking about a specific sub-feature/mode/flag NOT implemented there (so naive grep hits the real file, forcing `read` before concluding absence).
5. Faithfully match each slot's `style` so unanswerable queries are indistinguishable from real developer prompts.
"""

VERIFY_SYSTEM = """\
You are a strict codebase verification auditor.
Given a code-search query, its claimed absent feature rationale, and ripgrep matches from the checked-out commit, decide whether the query is TRULY UNANSWERABLE in this commit (i.e., the specific requested flag/algorithm/class/sub-feature does NOT exist, even if loosely related modules exist).
Return ONLY valid JSON:
{"truly_unanswerable": true, "reason": "1 concise sentence"}
If the requested feature or a clear direct equivalent IS implemented in the matches, return {"truly_unanswerable": false, "reason": "..."}.
"""


_parse_json = extract_json_object


def _call_llm(client: OpenAI, system: str, user: str, temperature: float = 0.75, max_tokens: int = 2400) -> str:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return str(chat(client, MODEL, msgs, temperature=temperature, max_tokens=max_tokens).get("content") or "")


def _rg_search(root: Path, pattern: str, max_hits: int = 8) -> list[str]:
    if not pattern or len(pattern.strip()) < 3:
        return []
    try:
        proc = subprocess.run(
            ["rg", "--no-heading", "--line-number", "--with-filename", "-i", "-F", "-m", "2", pattern.strip()],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=8,
        )
        if proc.returncode not in (0, 1):
            return []
        return [ln[:200] for ln in proc.stdout.splitlines() if ln][:max_hits]
    except Exception:
        return []


def _collect_repo_context(root: Path, seed: int) -> tuple[str, list[str]]:
    proc = subprocess.run(
        ["rg", "--files", "--glob", "!tests/**", "--glob", "!test/**", "--glob", "!docs/**", "--glob", "!*.md"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=15,
    )
    all_prod = [ln for ln in proc.stdout.splitlines() if ln and not ln.startswith(".")]
    rng = random.Random(seed)
    code_exts = (".py", ".rs", ".go", ".cpp", ".cc", ".cu", ".h", ".hpp", ".ts", ".js")
    code_files = [p for p in all_prod if p.endswith(code_exts)]
    sample_tree = sorted(rng.sample(all_prod, min(70, len(all_prod)))) if all_prod else []

    # Pick 3 rich mid-size code files for grounded near-miss & domain authenticity
    rng.shuffle(code_files)
    snippets: list[str] = []
    snippet_files: list[str] = []
    for p in code_files:
        if len(snippets) >= 3:
            break
        fp = root / p
        try:
            sz = fp.stat().st_size
            if 1500 <= sz <= 80_000:
                lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
                chunk = "\n".join(f"{i+1}: {ln}" for i, ln in enumerate(lines[:65]))
                snippets.append(f"--- {p} (lines 1-65) ---\n{chunk[:1800]}")
                snippet_files.append(p)
        except Exception:
            continue

    ctx = f"Sample production files ({len(all_prod)} total prod files):\n" + "\n".join(sample_tree)
    if snippets:
        ctx += "\n\nCode snippets from this exact commit:\n" + "\n\n".join(snippets)
    return ctx, snippet_files


def _has_giveaway(query: str) -> bool:
    low = query.lower()
    if any(g in low for g in FORBIDDEN_GIVEAWAYS):
        return True
    # Reject explicit file paths like foo/bar.py
    if re.search(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.(py|rs|go|cpp|cc|cu|h|hpp|ts|js)\b", query):
        return True
    return False


def _generate_for_repo(
    repo: str,
    commit_rows: list[dict[str, Any]],
    target_count: int,
    split_tag: str,
    pool: CheckoutPool,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    # Sample up to 3 distinct base_commits for this repo
    by_commit: dict[str, dict[str, Any]] = {}
    for r in commit_rows:
        by_commit.setdefault(r["base_commit"], r)
    commits = sorted(by_commit.keys())
    rng.shuffle(commits)
    chosen_commits = commits[: max(1, min(3, (target_count + 3) // 4))]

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
            # Over-request slightly (+2) to absorb verification rejections cleanly
            req_n = min(6, need_here + 2)
            lease = pool.acquire(repo, commit)
            try:
                ctx, _ = _collect_repo_context(lease.path, seed=seed + c_idx * 31)
                specs = []
                for k in range(req_n):
                    arch_name, arch_desc = ARCHETYPES[(slot_global + k) % len(ARCHETYPES)]
                    st_name, st_desc = STYLES[(slot_global + k) % len(STYLES)]
                    specs.append(
                        {
                            "slot_id": k,
                            "archetype": arch_name,
                            "archetype_rule": arch_desc,
                            "style": st_name,
                            "style_rule": st_desc,
                        }
                    )
                slot_global += req_n

                prior_note = ""
                if accepted:
                    prior_note = "\nAlready generated queries for this repo (DO NOT repeat these topics):\n" + "\n".join(
                        f"- {a['query'][:120]}" for a in accepted[-8:]
                    )

                user_msg = (
                    f"Repository: {repo} (language: {lang}, commit: {commit[:10]})\n\n"
                    f"{ctx}\n{prior_note}\n\n"
                    f"Generate {req_n} distinct unanswerable queries matching these exact slots:\n"
                    f"{json.dumps(specs, indent=2)}"
                )
                raw = _call_llm(client, GEN_BATCH_SYSTEM, user_msg, temperature=0.8)
                parsed = _parse_json(raw)
                items = parsed.get("items") or []

                spec_by_id = {sp["slot_id"]: sp for sp in specs}
                for it in items:
                    if len(accepted) >= target_count:
                        break
                    sid = int(it.get("slot_id", -1))
                    sp = spec_by_id.get(sid) or specs[0]
                    q = str(it.get("query") or "").strip()
                    if len(q) < 20 or _has_giveaway(q):
                        continue
                    q_key = re.sub(r"\W+", " ", q.lower()).strip()
                    if q_key in seen_queries:
                        continue
                    absent_ids = [str(x).strip() for x in (it.get("absent_identifiers") or []) if str(x).strip()]
                    dist_ids = [str(x).strip() for x in (it.get("distractor_identifiers") or []) if str(x).strip()]
                    rationale = str(it.get("rationale") or "").strip()
                    if not absent_ids:
                        continue

                    # Programmatic rg verification across absent_identifiers
                    absent_hits: dict[str, list[str]] = {}
                    for term in absent_ids[:4]:
                        hits = _rg_search(lease.path, term, max_hits=6)
                        if hits:
                            absent_hits[term] = hits

                    # For near_miss_distractor, also check distractor exists (best-effort)
                    dist_hits: dict[str, list[str]] = {}
                    for term in dist_ids[:2]:
                        hits = _rg_search(lease.path, term, max_hits=4)
                        if hits:
                            dist_hits[term] = hits

                    verified = False
                    verify_reason = "rg confirmed 0 hits for all absent_identifiers"
                    if not absent_hits:
                        # Clean 0-hit on all absent identifiers!
                        # Double-check with LLM only if near_miss had zero distractor hits (still valid) or clean pass
                        verified = True
                    else:
                        # Some substring matched: audit strictly via gpt-6.2-sol
                        v_user = (
                            f"Repo: {repo}\nQuery: {q}\nClaimed absent rationale: {rationale}\n"
                            f"Ripgrep matches on absent_identifiers:\n{json.dumps(absent_hits, indent=2)[:2800]}"
                        )
                        try:
                            v_raw = _call_llm(client, VERIFY_SYSTEM, v_user, temperature=0.0, max_tokens=250)
                            v_obj = _parse_json(v_raw)
                            if bool(v_obj.get("truly_unanswerable")):
                                verified = True
                                verify_reason = str(v_obj.get("reason") or "LLM verified absent despite partial hits")
                        except Exception:
                            verified = False

                    if not verified:
                        continue

                    seen_queries.add(q_key)
                    tid_hash = hashlib.sha1(f"{split_tag}:{repo}:{commit}:{q}".encode()).hexdigest()[:10]
                    accepted.append(
                        {
                            "task_id": f"unans_{split_tag}_{tid_hash}",
                            "repo": repo,
                            "base_commit": commit,
                            "language": lang,
                            "query_type": "unanswerable_synthetic",
                            "archetype": sp["archetype"],
                            "query_style": sp["style"],
                            "query": q,
                            "absent_identifiers": absent_ids,
                            "distractor_identifiers": dist_ids,
                            "distractor_rg_hits": len(dist_hits),
                            "absent_rg_hits": sum(len(v) for v in absent_hits.values()),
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
    print(f"[{split_name}] {len(repos)} repos, existing={len(existing)}, todo_repos={len(todo)}, target={min(max_total, len(repos)*per_repo)}")
    if not todo:
        return existing[:max_total]

    pool = CheckoutPool(repos_dir=repos_dir, mount_dir=pool_dir, max_entries=max(16, concurrency * 2))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    all_rows = list(existing)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {
            ex.submit(
                _generate_for_repo,
                repo,
                by_repo[repo],
                need,
                split_name,
                pool,
                seed + idx * 997,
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
                        f"  [{split_name}] {repo}: +{len(rows)} verified (total={len(all_rows)}, elapsed={time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
            except Exception as exc:
                print(f"  [{split_name}] ERROR on {repo}: {exc}", flush=True)

    # Trim cleanly if max_total set
    if max_total > 0 and len(all_rows) > max_total:
        all_rows = all_rows[:max_total]
        with out_jsonl.open("w", encoding="utf-8") as fh:
            for row in all_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    arch_c = Counter(r["archetype"] for r in all_rows)
    style_c = Counter(r["query_style"] for r in all_rows)
    print(f"[{split_name}] DONE: {len(all_rows)} verified tasks -> {out_jsonl}")
    print(f"  archetypes: {dict(arch_c)}")
    print(f"  styles:     {dict(style_c)}")
    return all_rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["train", "test", "both"], default="both")
    p.add_argument("--train-per-repo", type=int, default=10, help="Tasks per train repo (36 * 10 = 360)")
    p.add_argument("--test-per-repo", type=int, default=11, help="Tasks per unseen test repo (6 * 11 -> trim to 64)")
    p.add_argument("--test-max", type=int, default=64)
    p.add_argument("--repos-dir", type=Path, default=Path("data/repos"))
    p.add_argument("--pool-dir", type=Path, default=Path("/tmp/mle_grep_unans_gen_pool"))
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    if args.split in ("test", "both"):
        run_split(
            split_name="test",
            src_parquet=Path("data/dataset/test.parquet"),
            out_jsonl=Path("data/unanswerable/l12_test.jsonl"),
            per_repo=args.test_per_repo,
            max_total=args.test_max,
            repos_dir=args.repos_dir,
            pool_dir=args.pool_dir,
            concurrency=min(6, args.concurrency),
            seed=args.seed + 10000,
        )
    if args.split in ("train", "both"):
        run_split(
            split_name="train",
            src_parquet=Path("data/dataset/train.parquet"),
            out_jsonl=Path("data/unanswerable/l12_train.jsonl"),
            per_repo=args.train_per_repo,
            max_total=0,
            repos_dir=args.repos_dir,
            pool_dir=args.pool_dir,
            concurrency=args.concurrency,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()

"""Async multi-variant LLM query paraphrasing via any OpenAI-compatible endpoint.

Generates 6 contrasting developer/agent query styles in a single LLM call per task, with a resumable JSONL cache.
The endpoint and key come from `OPENAI_BASE_URL` / `OPENAI_API_KEY` unless set in `ParaphraseConfig`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from mle_grep_env.llm import achat, make_async_client
from mle_grep_env.utils import PARAPHRASE_STYLE_COLUMNS, extract_json_object, iter_jsonl, load_jsonl

logger = logging.getLogger(__name__)

VARIANT_STYLES: list[tuple[str, str]] = [
    ("terse_ide", "Very short, blunt IDE/Slack question (8-20 words). Lowercase and direct, zero fluff."),
    (
        "noisy_casual",
        "Rough, unpolished, telegraphic developer note (10-28 words). Use natural fragments, "
        "dashes, missing punctuation, or common dev shorthand (e.g. req, cfg, mm, impl, init, err) "
        "like someone typing fast in an editor chat—not polished prose.",
    ),
    (
        "symptom_debug",
        "Engineer actively debugging a broken behavior, crash, or mismatch (2-3 natural sentences). "
        "Lead with the concrete symptom, config, or error they observed, then ask where it happens.",
    ),
    (
        "agent_handoff",
        "Direct search instruction from a parent coding agent to a fast repo-search subagent "
        "(1-2 crisp technical sentences, imperative tone).",
    ),
    (
        "feature_plan",
        "Engineer scoping a new change or fix before knowing which files to touch (1-3 natural sentences). "
        "State what behavior needs to change or be supported and ask where the relevant wiring lives.",
    ),
    (
        "arch_how",
        "Pure codebase comprehension / onboarding question ('How does X work?'). "
        "Do NOT frame as a bug or a requested change—just ask how this mechanism or data flow works end-to-end (1-2 sentences).",
    ),
]

STYLE_NAMES: tuple[str, ...] = tuple(name for name, _ in VARIANT_STYLES)
STYLE_COLUMNS: tuple[str, ...] = PARAPHRASE_STYLE_COLUMNS

_COMMON_JSON_SCHEMA = """\
Return ONLY valid JSON with this exact schema:
{
  "variants": [
    {"style": "terse_ide", "query": "..."},
    {"style": "noisy_casual", "query": "..."},
    {"style": "symptom_debug", "query": "..."},
    {"style": "agent_handoff", "query": "..."},
    {"style": "feature_plan", "query": "..."},
    {"style": "arch_how", "query": "..."}
  ]
}"""

ISSUE_SYSTEM_PROMPT = f"""\
You distill a real GitHub issue report into 6 contrasting, realistic code-search queries for training a fast repository-search agent.

{_COMMON_JSON_SCHEMA}

Task: The input is ALREADY a user-reported bug or request, often buried inside verbose logs, templates, or repro scripts. Distill the core problem and diversify the phrasing across all 6 styles.

Strict rules for EVERY variant:
1. Keep authentic user-visible signals: exact error messages, runtime symptoms, CLI flags, env vars, model/checkpoint names, config keys, hardware/backend details, or public APIs.
2. Compress away GitHub issue template headings, environment dumps, markdown formatting, and boilerplate checklists.
3. NEVER include repository file paths (e.g., `vllm/engine/foo.py`), stack-trace line numbers, issue/PR numbers, or GitHub URLs.
4. NEVER output literal placeholders like `<file>`, `<symbol>`, `<N>`, or `<github-link>`. Smoothly describe the behavior instead.
5. NEVER ask to locate unit tests or test files (ground truth targets production source code only).
6. Make the 6 variants genuinely distinct in length, tone, and structure—do NOT repeat the same sentence with minor synonym swaps.
"""

PR_SYSTEM_PROMPT = f"""\
You back-translate a merged GitHub pull request description into 6 contrasting, PRE-DISCOVERY code-search queries for training a fast repository-search agent.

{_COMMON_JSON_SCHEMA}

Task: The input was written in HINDSIGHT by an engineer who already found the files and implemented the fix. You MUST invert the completed solution back into the underlying problem, bug, requirement, or architecture question BEFORE anyone searched the codebase.

Strict rules for EVERY variant:
1. STRICT HINDSIGHT REMOVAL: Never describe the implemented solution, refactoring design, or diff ("this PR", "moved X into hook Y", "added field Z"). Ask as if you haven't read the code yet.
2. STRIP INTERNAL SYMBOLS: Do NOT copy internal class names, struct names, private/helper method names (e.g., `_copy`, `Foo::bar_helper`, `InternalStats.field`), or implementation mechanics mentioned by the PR author. DO keep externally visible signals and backend/plugin names a user or engineer would know beforehand: CLI flags, env vars, backend/transport/hardware names (e.g., UCX, NCCL, CUDA, Triton, FA3, NIXL, GDS, MLX, CPU), Prometheus metric names, HTTP endpoints, error messages, model names, or high-level subsystem names.
3. NEVER mention repository file paths (e.g., `vllm/engine/foo.py`), line numbers, commit hashes, PR numbers, or GitHub URLs.
4. NEVER output literal placeholders like `<file>`, `<symbol>`, `<N>`, or `<github-link>`. Smoothly describe the concept instead.
5. NEVER ask to locate unit tests or test files (ground truth targets production source code only).
6. Make the 6 variants genuinely distinct in length, tone, and structure—do NOT repeat the same sentence with minor synonym swaps. No markdown headers or bullet lists.
"""

PROMPT_VERSION = "v3_6styles_split"


@dataclass
class ParaphraseConfig:
    base_url: str | None = None  # default: $OPENAI_BASE_URL
    model: str = "gpt-6-luna"
    api_key: str | None = None
    temperature: float = 0.8
    max_tokens: int = 1000
    timeout_seconds: float = 90.0
    concurrency: int = 16
    max_attempts: int = 4
    log_every: int = 100


def select_system_prompt(query_type: str) -> str:
    return ISSUE_SYSTEM_PROMPT if "issue" in (query_type or "") else PR_SYSTEM_PROMPT


def build_user_prompt(repo: str, language: str, query_type: str, raw_query: str) -> str:
    is_issue = "issue" in (query_type or "")
    source_kind = "GitHub issue" if is_issue else "merged pull request description (written after the fix)"
    action = (
        "Distill this GitHub issue into 6 contrasting pre-discovery code-search queries as JSON:"
        if is_issue
        else "Back-translate this PR description into 6 contrasting pre-discovery code-search queries (stripping solution/internal symbol leaks) as JSON:"
    )
    style_guide = "\n".join(f"- {name}: {desc}" for name, desc in VARIANT_STYLES)
    return (
        f"Repository: {repo} (primary language: {language})\n"
        f"Source type: {source_kind}\n\n"
        f"Styles to generate:\n{style_guide}\n\n"
        f"Original text:\n{raw_query[:3500]}\n\n"
        f"{action}"
    )


def parse_variants_response(raw_content: str) -> dict[str, str]:
    """Parse JSON variant mapping `{style_name: query}` from model output."""
    parsed = extract_json_object(raw_content)
    raw_variants = parsed.get("variants")
    if not isinstance(raw_variants, list) or not raw_variants:
        raise ValueError(f"Expected non-empty 'variants' list in JSON: {raw_content[:200]}")

    valid_styles = set(STYLE_NAMES)
    by_style: dict[str, str] = {}
    for item in raw_variants:
        if not isinstance(item, dict):
            continue
        style = str(item.get("style") or "").strip()
        q = _clean_query_text(str(item.get("query") or ""))
        if style in valid_styles and len(q) >= 15 and style not in by_style:
            by_style[style] = q

    if missing := [s for s in STYLE_NAMES if s not in by_style]:
        raise ValueError(f"Missing expected styles in model response: {missing}")
    return by_style


def _clean_query_text(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip()
    text = re.sub(r"<(?:file|symbol|N|github-link)>", "the relevant code", text)
    return re.sub(r"\s+", " ", text).strip()


async def call_multi_variant_completion_async(
    client: AsyncOpenAI,
    cfg: ParaphraseConfig,
    user_prompt: str,
    system_prompt: str,
) -> dict[str, str]:
    """Ask for all 6 variants in one completion; retry on blank or unparseable replies.
    Rate limits and server errors are retried inside the SDK client."""
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    last_err: Exception | None = None
    for attempt in range(1, cfg.max_attempts + 1):
        msg = await achat(client, cfg.model, messages, temperature=cfg.temperature, max_tokens=cfg.max_tokens)
        content = (msg.get("content") or "").strip()
        try:
            if not content:
                raise ValueError("Blank completion content returned")
            return parse_variants_response(content)
        except (ValueError, json.JSONDecodeError) as exc:
            last_err = exc
            logger.warning("Unusable completion (attempt %d/%d): %s", attempt, cfg.max_attempts, exc)
    raise RuntimeError(f"Multi-variant completion failed after {cfg.max_attempts} attempts: {last_err}")


def _extract_cached_variants(rec: dict[str, Any]) -> dict[str, str] | None:
    raw = rec.get("variants")
    if isinstance(raw, dict) and all(isinstance(raw.get(s), str) and raw[s] for s in STYLE_NAMES):
        return {s: raw[s] for s in STYLE_NAMES}
    return None


async def paraphrase_dataset_async(
    input_path: Path,
    output_path: Path,
    cache_path: Path,
    cfg: ParaphraseConfig,
    limit: int | None = None,
    only_query_types: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Generate 6 contrasting variants per task asynchronously and write flat `query_<style>` columns."""
    rows = load_jsonl(input_path)
    if limit is not None:
        rows = rows[:limit]

    cache: dict[str, dict[str, str]] = {}
    for rec in iter_jsonl(cache_path, skip_invalid=True):
        if rec.get("task_id") and rec.get("model") == cfg.model and rec.get("prompt_version") == PROMPT_VERSION:
            if extracted := _extract_cached_variants(rec):
                cache[rec["task_id"]] = extracted

    allowed_types = set(only_query_types) if only_query_types else None
    to_generate = [
        row for row in rows if row["task_id"] not in cache and (allowed_types is None or row.get("query_type") in allowed_types)
    ]

    logger.info(
        "Generating %d query variants for %d rows via %s (%s, concurrency=%d) [cached=%d, total=%d]",
        len(STYLE_NAMES), len(to_generate), cfg.model, cfg.base_url, cfg.concurrency, len(rows) - len(to_generate), len(rows),
    )

    generated = failed = 0
    started = time.monotonic()
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if to_generate:
        concurrency = max(1, min(cfg.concurrency, len(to_generate)))
        sem = asyncio.Semaphore(concurrency)
        async with make_async_client(cfg.base_url, cfg.api_key, timeout=cfg.timeout_seconds) as client:
            with cache_path.open("a", encoding="utf-8") as cfh:

                async def _run_one(row: dict[str, Any]) -> tuple[str, dict[str, str] | None, str, str | None]:
                    async with sem:
                        qtype = row.get("query_type", "real_pr")
                        prompt = build_user_prompt(row["repo"], row.get("language", "unknown"), qtype, row["query"])
                        try:
                            variants = await call_multi_variant_completion_async(
                                client=client, cfg=cfg, user_prompt=prompt, system_prompt=select_system_prompt(qtype)
                            )
                            return row["task_id"], variants, row["query"], None
                        except Exception as exc:
                            return row["task_id"], None, row["query"], str(exc)

                tasks = [asyncio.create_task(_run_one(row)) for row in to_generate]
                for done, coro in enumerate(asyncio.as_completed(tasks), start=1):
                    tid, variants, orig, err = await coro
                    if variants is not None:
                        cache[tid] = variants
                        cfh.write(
                            json.dumps(
                                {"task_id": tid, "model": cfg.model, "prompt_version": PROMPT_VERSION, "variants": variants, "original_query": orig},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        cfh.flush()
                        generated += 1
                    else:
                        failed += 1
                        logger.error("Failed to generate variants for %s: %s", tid, err)

                    if done % max(1, cfg.log_every) == 0 or done == len(tasks):
                        elapsed = max(0.001, time.monotonic() - started)
                        rate = done / elapsed
                        eta_min = (len(tasks) - done) / max(rate, 1e-6) / 60.0
                        logger.info(
                            "Paraphrase progress: %d/%d done (ok=%d, failed=%d) | %.2f rows/s | ETA %.1f min",
                            done, len(tasks), generated, failed, rate, eta_min,
                        )

    elapsed_total = max(0.001, time.monotonic() - started)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    enriched_rows = 0
    tmp_out = output_path.with_suffix(".jsonl.tmp")
    with tmp_out.open("w", encoding="utf-8") as out_fh:
        for row in rows:
            eligible = allowed_types is None or row.get("query_type") in allowed_types
            variants = cache.get(row["task_id"]) if eligible else None
            if variants:
                enriched_rows += 1
            new_row = {
                "task_id": row["task_id"],
                "repo": row["repo"],
                "base_commit": row["base_commit"],
                "language": row["language"],
                "query_type": row["query_type"],
                "changed_lines": row.get("changed_lines"),
                "query": row["query"],
                **{f"query_{name}": (variants[name] if variants else "") for name in STYLE_NAMES},
                "gt_files": row["gt_files"],
                "gt_spans": row["gt_spans"],
                "neutral_files": row["neutral_files"],
            }
            out_fh.write(json.dumps(new_row, ensure_ascii=False) + "\n")
    tmp_out.replace(output_path)

    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "cache_path": str(cache_path),
        "model": cfg.model,
        "concurrency": cfg.concurrency,
        "total_rows": len(rows),
        "enriched_rows": enriched_rows,
        "newly_generated_tasks": generated,
        "failed": failed,
        "elapsed_seconds": round(elapsed_total, 2),
        "rows_per_second": round(generated / elapsed_total, 2) if generated else 0.0,
        "variant_columns": list(STYLE_COLUMNS),
    }


def paraphrase_dataset(
    input_path: Path,
    output_path: Path,
    cache_path: Path,
    cfg: ParaphraseConfig,
    limit: int | None = None,
    only_query_types: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Synchronous wrapper around `paraphrase_dataset_async`."""
    return asyncio.run(
        paraphrase_dataset_async(
            input_path=input_path,
            output_path=output_path,
            cache_path=cache_path,
            cfg=cfg,
            limit=limit,
            only_query_types=only_query_types,
        )
    )

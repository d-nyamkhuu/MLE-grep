"""Tests for async 6-style flat-column multi-variant LLM query paraphrasing module."""

from __future__ import annotations

import json
from pathlib import Path

from mle_grep_data.paraphraser import (
    ISSUE_SYSTEM_PROMPT,
    PR_SYSTEM_PROMPT,
    STYLE_COLUMNS,
    STYLE_NAMES,
    ParaphraseConfig,
    paraphrase_dataset,
    parse_variants_response,
    select_system_prompt,
)


def test_parse_variants_response_with_code_fences_and_placeholders():
    raw = """```json
    {
      "variants": [
        {"style": "terse_ide", "query": "where is <symbol> handled in <file>?"},
        {"style": "noisy_casual", "query": "qwen3 cudagraph capture vs replay input mismatch — where checked??"},
        {"style": "symptom_debug", "query": "Serving Qwen3 crashes on capture/replay input count mismatch."},
        {"style": "agent_handoff", "query": "Locate the cudagraph capture and replay input validation logic."},
        {"style": "feature_plan", "query": "Need to update default video limits per prompt in the Rust frontend."},
        {"style": "arch_how", "query": "How does breakable CUDA graph capture verify tensor inputs on replay?"}
      ]
    }
    ```"""
    variants = parse_variants_response(raw)
    assert set(variants.keys()) == set(STYLE_NAMES)
    assert "<symbol>" not in variants["terse_ide"]
    assert "<file>" not in variants["terse_ide"]


def test_paraphrase_dataset_async_flat_columns_and_cache(tmp_path: Path, monkeypatch):
    in_path = tmp_path / "dataset.jsonl"
    out_path = tmp_path / "dataset_paraphrased.jsonl"
    cache_path = tmp_path / "cache.jsonl"

    rows = [
        {
            "task_id": "vllm-1",
            "repo": "vllm-project/vllm",
            "base_commit": "abc",
            "language": "python",
            "query_type": "real_pr",
            "changed_lines": 18,
            "query": "Original PR text about cudagraph capture mismatch",
            "gt_files": ["a.py"],
            "gt_spans": [],
            "neutral_files": [],
        },
        {
            "task_id": "vllm-2",
            "repo": "vllm-project/vllm",
            "base_commit": "def",
            "language": "rust",
            "query_type": "real_issue_pr",
            "changed_lines": 7,
            "query": "Original issue text about video limit fallback",
            "gt_files": ["b.rs"],
            "gt_spans": [],
            "neutral_files": [],
        },
    ]
    in_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    calls = []

    async def fake_call(client, cfg, user_prompt, system_prompt):
        calls.append((user_prompt, system_prompt))
        return {
            "terse_ide": "where is cudagraph input check?",
            "noisy_casual": "cudagraph capture 3 inputs vs replay 2 — where validated",
            "symptom_debug": "Seeing 3 inputs at capture vs 2 at replay on GB10.",
            "agent_handoff": "Locate cudagraph capture/replay input validation.",
            "feature_plan": "Need to align dummy input counts during cudagraph capture.",
            "arch_how": "How does breakable CUDA graph capture validate replay tensor inputs?",
        }

    assert select_system_prompt("real_issue_pr") == ISSUE_SYSTEM_PROMPT
    assert select_system_prompt("real_pr") == PR_SYSTEM_PROMPT

    monkeypatch.setattr("mle_grep_data.paraphraser.call_multi_variant_completion_async", fake_call)

    cfg = ParaphraseConfig(model="gpt-6-luna", concurrency=2, log_every=1)
    rep1 = paraphrase_dataset(in_path, out_path, cache_path, cfg)
    assert rep1["newly_generated_tasks"] == 2
    assert rep1["enriched_rows"] == 2
    assert rep1["variant_columns"] == list(STYLE_COLUMNS)
    assert len(calls) == 2
    assert {c[1] for c in calls} == {PR_SYSTEM_PROMPT, ISSUE_SYSTEM_PROMPT}

    # Second run reuses cache with 0 API calls
    rep2 = paraphrase_dataset(in_path, out_path, cache_path, cfg)
    assert rep2["newly_generated_tasks"] == 0
    assert rep2["enriched_rows"] == 2
    assert len(calls) == 2

    out_rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(out_rows) == 2
    row0 = out_rows[0]
    assert row0["query"] == "Original PR text about cudagraph capture mismatch"
    assert row0["changed_lines"] == 18
    for col in STYLE_COLUMNS:
        assert row0[col]

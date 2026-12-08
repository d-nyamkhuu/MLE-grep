"""Tests for Hugging Face split generation, zero-leakage assertions, and Parquet export."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq

from mle_grep_data.publisher import export_huggingface_bundle


def _make_row(repo: str, num: int, lang: str = "python") -> dict:
    slug = repo.replace("/", "__")
    return {
        "task_id": f"{slug}-{num}",
        "repo": repo,
        "base_commit": f"commit{num:04d}",
        "language": lang,
        "query_type": "real_issue_pr",
        "changed_lines": 15,
        "query": f"Original query {num}",
        "query_terse_ide": f"terse {num}",
        "query_noisy_casual": f"noisy {num}",
        "query_symptom_debug": f"debug {num}",
        "query_agent_handoff": f"handoff {num}",
        "query_feature_plan": f"plan {num}",
        "query_arch_how": f"how {num}",
        "gt_files": ["a.py"],
        "gt_spans": [{"file": "a.py", "start": 1, "end": 10, "symbol": "foo"}],
        "neutral_files": ["b.py"],
    }


def test_export_hf_splits_zero_leakage_and_parquet(tmp_path: Path):
    ds_path = tmp_path / "dataset_paraphrased.jsonl"
    audit_path = tmp_path / "audit.jsonl"
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    rows = []
    audits = []
    raw_by_repo = {}

    # 20 train-repo rows with monotonic merged_at timestamps
    for i in range(1, 21):
        r = _make_row("vllm-project/vllm", i)
        rows.append(r)
        audits.append(
            {
                "task_id": r["task_id"],
                "pr_number": i,
                "pr_url": f"https://github.com/vllm-project/vllm/pull/{i}",
                "issue_urls": [],
                "paths_scrubbed": True,
                "eval_holdout_warning": False,
            }
        )
        raw_by_repo.setdefault("vllm-project__vllm", []).append(
            {"repo": "vllm-project/vllm", "number": i, "merged_at": f"2026-01-{i:02d}T00:00:00Z"}
        )

    # 3 held-out test repo rows (including scikit-learn overlap)
    for idx, (repo, overlap) in enumerate(
        [("sgl-project/sglang", False), ("scikit-learn/scikit-learn", True)], start=1
    ):
        r = _make_row(repo, 100 + idx)
        rows.append(r)
        audits.append(
            {
                "task_id": r["task_id"],
                "pr_number": 100 + idx,
                "pr_url": f"https://github.com/{repo}/pull/{100 + idx}",
                "issue_urls": [],
                "paths_scrubbed": False,
                "eval_holdout_warning": overlap,
            }
        )
        slug = repo.replace("/", "__")
        raw_by_repo.setdefault(slug, []).append(
            {"repo": repo, "number": 100 + idx, "merged_at": "2026-02-01T00:00:00Z"}
        )

    ds_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    audit_path.write_text("\n".join(json.dumps(a) for a in audits) + "\n", encoding="utf-8")
    for slug, recs in raw_by_repo.items():
        (raw_dir / f"{slug}_prs.jsonl").write_text("\n".join(json.dumps(x) for x in recs) + "\n", encoding="utf-8")

    export_dir = tmp_path / "hf_export"
    summary = export_huggingface_bundle(
        dataset_path=ds_path,
        audit_path=audit_path,
        raw_dir=raw_dir,
        export_dir=export_dir,
        repo_id="nyamkhuu/MLE-grep",
        test_repos=["sgl-project/sglang", "scikit-learn/scikit-learn"],
        val_ratio=0.10,
    )

    assert summary["total_examples"] == 22
    assert summary["splits"]["train"]["num_examples"] == 18
    assert summary["splits"]["validation"]["num_examples"] == 2
    assert summary["splits"]["test"]["num_examples"] == 2
    assert (export_dir / "README.md").exists()

    val_tbl = pq.read_table(export_dir / "data" / "validation-00000-of-00001.parquet").to_pylist()
    assert [r["task_id"] for r in val_tbl] == ["vllm-project__vllm-19", "vllm-project__vllm-20"]

    test_tbl = pq.read_table(export_dir / "data" / "test-00000-of-00001.parquet").to_pylist()
    assert any(r["in_swebench_verified"] for r in test_tbl)

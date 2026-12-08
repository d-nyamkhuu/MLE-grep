"""Dataset splitting, Parquet export, and Hugging Face Dataset Card generation for MLE-grep."""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from mle_grep_data.paraphraser import STYLE_COLUMNS
from mle_grep_env.utils import atomic_write_text, iter_jsonl

logger = logging.getLogger(__name__)

ARROW_SCHEMA = pa.schema(
    [
        pa.field("task_id", pa.string()),
        pa.field("repo", pa.string()),
        pa.field("base_commit", pa.string()),
        pa.field("language", pa.string()),
        pa.field("query_type", pa.string()),
        pa.field("changed_lines", pa.int32()),
        pa.field("query", pa.string()),
        *(pa.field(col, pa.string()) for col in STYLE_COLUMNS),
        pa.field("gt_files", pa.list_(pa.string())),
        pa.field(
            "gt_spans",
            pa.list_(
                pa.struct(
                    [
                        pa.field("file", pa.string()),
                        pa.field("start", pa.int32()),
                        pa.field("end", pa.int32()),
                        pa.field("symbol", pa.string()),
                    ]
                )
            ),
        ),
        pa.field("neutral_files", pa.list_(pa.string())),
        pa.field("merged_at", pa.string()),
        pa.field("pr_url", pa.string()),
        pa.field("issue_urls", pa.list_(pa.string())),
        pa.field("paths_scrubbed", pa.bool_()),
        pa.field("in_swebench_verified", pa.bool_()),
    ]
)


def _load_merged_at_index(raw_dir: Path) -> dict[tuple[str, int], str]:
    merged_at: dict[tuple[str, int], str] = {}
    if not raw_dir.exists():
        return merged_at
    for pr_file in sorted(raw_dir.glob("*_prs.jsonl")):
        for rec in iter_jsonl(pr_file, skip_invalid=True):
            repo, num = rec.get("repo"), rec.get("number")
            if repo and isinstance(num, int):
                merged_at[(repo, num)] = rec.get("merged_at") or rec.get("created_at") or ""
    return merged_at


def enrich_and_split_rows(
    dataset_path: Path,
    audit_path: Path,
    raw_dir: Path,
    test_repos: Sequence[str],
    val_ratio: float = 0.05,
) -> dict[str, list[dict[str, Any]]]:
    """Enrich paraphrased rows with provenance metadata and build zero-leakage splits."""
    audit_idx = {rec["task_id"]: rec for rec in iter_jsonl(audit_path) if rec.get("task_id")}
    merged_idx = _load_merged_at_index(raw_dir)
    test_repo_set = {r.lower() for r in test_repos}

    test_rows: list[dict[str, Any]] = []
    train_pool_by_repo: dict[str, list[dict[str, Any]]] = {}

    for row in iter_jsonl(dataset_path):
        tid = row["task_id"]
        audit = audit_idx.get(tid, {})
        pr_num = audit.get("pr_number")
        if pr_num is None and "-" in tid:
            try:
                pr_num = int(tid.rsplit("-", 1)[-1])
            except ValueError:
                pr_num = None
        merged_at = merged_idx.get((row["repo"], pr_num), "") if pr_num is not None else ""

        enriched = {
            "task_id": tid,
            "repo": row["repo"],
            "base_commit": row["base_commit"],
            "language": row["language"],
            "query_type": row["query_type"],
            "changed_lines": int(row.get("changed_lines") or audit.get("changed_lines") or 0),
            "query": row["query"],
            **{col: str(row.get(col) or "") for col in STYLE_COLUMNS},
            "gt_files": list(row["gt_files"]),
            "gt_spans": [
                {"file": str(sp["file"]), "start": int(sp["start"]), "end": int(sp["end"]), "symbol": str(sp["symbol"])}
                for sp in row["gt_spans"]
            ],
            "neutral_files": list(row["neutral_files"]),
            "merged_at": merged_at,
            "pr_url": str(audit.get("pr_url") or ""),
            "issue_urls": [str(u) for u in (audit.get("issue_urls") or [])],
            "paths_scrubbed": bool(audit.get("paths_scrubbed", False)),
            "in_swebench_verified": bool(audit.get("eval_holdout_warning", False)),
        }
        if row["repo"].lower() in test_repo_set:
            test_rows.append(enriched)
        else:
            train_pool_by_repo.setdefault(row["repo"], []).append(enriched)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for _, repo_rows in sorted(train_pool_by_repo.items()):
        ordered = sorted(repo_rows, key=lambda r: (r["merged_at"], r["task_id"]))
        n_val = max(1, int(math.floor(len(ordered) * val_ratio))) if len(ordered) >= 10 else 0
        if n_val > 0:
            train_rows.extend(ordered[:-n_val])
            val_rows.extend(ordered[-n_val:])
        else:
            train_rows.extend(ordered)

    test_rows.sort(key=lambda r: (r["repo"], r["merged_at"], r["task_id"]))
    _verify_split_integrity(train_rows, val_rows, test_rows, test_repo_set)
    return {"train": train_rows, "validation": val_rows, "test": test_rows}


def _verify_split_integrity(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    test_repo_set: set[str],
) -> None:
    train_ids = {r["task_id"] for r in train_rows}
    val_ids = {r["task_id"] for r in val_rows}
    test_ids = {r["task_id"] for r in test_rows}
    if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
        raise ValueError("Task ID overlap detected between train/validation/test splits!")

    train_val_repos = {r["repo"].lower() for r in (*train_rows, *val_rows)}
    test_repos_all = test_repo_set | {r["repo"].lower() for r in test_rows}
    if train_val_repos & test_repos_all:
        raise ValueError("Repository overlap detected between train/val and repo-disjoint test split!")

    if any(r["in_swebench_verified"] for r in (*train_rows, *val_rows)):
        raise ValueError("SWE-bench Verified overlap repository leaked into train or validation split!")

    max_train_ts: dict[str, str] = {}
    for r in train_rows:
        if (ts := r["merged_at"]) and ts > max_train_ts.get(r["repo"], ""):
            max_train_ts[r["repo"]] = ts
    for r in val_rows:
        if (ts := r["merged_at"]) and (repo_max := max_train_ts.get(r["repo"], "")) and ts < repo_max:
            raise ValueError(f"Temporal leakage in {r['repo']}: validation merged_at {ts} < train max {repo_max}")


def export_huggingface_bundle(
    dataset_path: Path,
    audit_path: Path,
    raw_dir: Path,
    export_dir: Path,
    test_repos: Sequence[str],
    repo_id: str = "nyamkhuu/MLE-grep",
    val_ratio: float = 0.05,
) -> dict[str, Any]:
    """Create HF-ready Parquet splits + Dataset Card README.md under `export_dir`."""
    splits = enrich_and_split_rows(
        dataset_path=dataset_path, audit_path=audit_path, raw_dir=raw_dir, test_repos=test_repos, val_ratio=val_ratio
    )
    data_dir = export_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    split_stats: dict[str, Any] = {}
    for split_name, rows in splits.items():
        table = pa.Table.from_pylist(rows, schema=ARROW_SCHEMA)
        out_pq = data_dir / f"{split_name}-00000-of-00001.parquet"
        tmp_pq = out_pq.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp_pq, compression="zstd")
        tmp_pq.replace(out_pq)

        repos_count = Counter(r["repo"] for r in rows)
        split_stats[split_name] = {
            "num_examples": len(rows),
            "num_repos": len(repos_count),
            "num_bytes": out_pq.stat().st_size,
            "query_types": dict(Counter(r["query_type"] for r in rows)),
            "languages": dict(Counter(r["language"] for r in rows).most_common()),
            "repos": dict(repos_count.most_common()),
        }

    atomic_write_text(export_dir / "README.md", render_dataset_card(repo_id=repo_id, split_stats=split_stats, test_repos=test_repos))
    summary = {
        "repo_id": repo_id,
        "export_dir": str(export_dir),
        "total_examples": sum(s["num_examples"] for s in split_stats.values()),
        "splits": split_stats,
    }
    atomic_write_text(export_dir / "split_stats.json", json.dumps(summary, indent=2))
    return summary


def render_dataset_card(repo_id: str, split_stats: dict[str, Any], test_repos: Sequence[str]) -> str:
    total = sum(s["num_examples"] for s in split_stats.values())
    tr, va, te = split_stats["train"], split_stats["validation"], split_stats["test"]
    total_repos = len({r for s in split_stats.values() for r in s["repos"]})

    all_langs: Counter[str] = Counter()
    all_qtypes: Counter[str] = Counter()
    for s in split_stats.values():
        all_langs.update(s["languages"])
        all_qtypes.update(s["query_types"])

    denom = max(1, total)
    lang_rows = "\n".join(f"| `{lang}` | {cnt:,} | {cnt / denom * 100:.1f}% |" for lang, cnt in all_langs.most_common())
    test_repo_rows = "\n".join(f"| `{repo}` | {te['repos'][repo]:,} |" for repo in test_repos if te["repos"].get(repo, 0) > 0)
    styles_md = ", ".join(f"`{c}`" for c in STYLE_COLUMNS)
    styles_py = ",\n    ".join(f'"{c}"' for c in STYLE_COLUMNS)

    frontmatter = yaml.safe_dump(
        {
            "license": "apache-2.0",
            "task_categories": ["text-retrieval", "question-answering"],
            "language": ["en"],
            "tags": ["code-search", "code-localization", "reinforcement-learning", "grpo", "swe-grep", "machine-learning", "llm-inference", "polyglot"],
            "size_categories": ["10K<n<100K"],
            "pretty_name": "MLE-grep",
            "configs": [
                {
                    "config_name": "default",
                    "data_files": [{"split": sp, "path": f"data/{sp}-*"} for sp in ("train", "validation", "test")],
                }
            ],
            "dataset_info": {
                "splits": [{"name": sp, "num_examples": split_stats[sp]["num_examples"]} for sp in ("train", "validation", "test")]
            },
        },
        sort_keys=False,
    ).strip()

    return f"""---
{frontmatter}
---

# MLE-grep

**MLE-grep** is a polyglot, read-only **Multi-Turn Repository Search & Code Localization** RL dataset (inspired by Cognition's **SWE-grep** and Morph's **WarpGrep**) built specifically for **ML Engineers and Inference Engineers**.

It contains **{total:,} verified localization tasks** mined from merged Pull Requests and linked GitHub Issues across **{total_repos} flagship ML, LLM inference, distributed serving, KV-cache, GPU kernel, quantization, and post-training repositories**.

Every row includes:
- Exact pre-PR `base_commit` verified against local bare git clones (0 missing files / 0 out-of-bounds spans).
- Cleaned ground-truth `gt_files` and **`tree-sitter` AST symbol spans** (`gt_spans`) with tests, inline Rust `mod tests`, lockfiles, docs, and pure-new-file PRs stripped.
- **1-hop intra-repo `neutral_files`** (imported definitions/helpers) so GRPO rewards don't penalize thorough context gathering.
- **6 contrasting, pre-discovery paraphrased query columns** ({styles_md}) alongside the cleaned/80%-scrubbed original `query`.

---

## Splits (Zero Leakage)

| Split | Rows | Repos | Design |
|---|---:|---:|---|
| **`train`** | **{tr["num_examples"]:,}** | {tr["num_repos"]} | Earlier temporally per training repo (**100% SWE-bench Verified clean**) |
| **`validation`** | **{va["num_examples"]:,}** | {va["num_repos"]} | Newest temporally per training repo (zero future-commit leakage) |
| **`test`** | **{te["num_examples"]:,}** | {te["num_repos"]} | **Repo-disjoint held-out evaluation** across {te["num_repos"]} unseen repos |
| **Total** | **{total:,}** | **{total_repos}** | `{all_qtypes.get("real_issue_pr", 0):,}` `real_issue_pr` + `{all_qtypes.get("real_pr", 0):,}` `real_pr` |

### Held-Out `test` Repositories (Unseen During Training)

| Repository | Rows |
|---|---:|
{test_repo_rows}

---

## Language Distribution

| Language | Tasks | Share |
|---|---:|---:|
{lang_rows}

---

## Quick Start

```python
from datasets import load_dataset

ds = load_dataset("{repo_id}")
STYLES = [
    {styles_py},
]
row = ds["train"][0]
print(row["repo"], row["base_commit"][:8], row["query_terse_ide"])
```
"""

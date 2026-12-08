#!/usr/bin/env python3
"""Compare a trained model with its base model on their evaluate.py results, as Markdown tables.

    python scripts/report.py --base results/k2_base --model results/k2_step90 > results/report.md

Every episode is rescored offline with both Stage 3 reward presets (`stage3_dense`, `stage3_simple`), so runs
compare on the same reward whatever preset they were logged with. Model-vs-base differences come with paired
bootstrap 95% confidence intervals (10,000 resamples) and win/loss/tie counts; the capability benchmark uses
exact McNemar tests (scripts/eval/capability.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import bootstrap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing
from mle_grep_env.replay import parse_episode_record, score_episode
from mle_grep_env.reward import RewardConfig

sys.path.insert(0, str(Path(__file__).resolve().parent / "eval"))
from capability import compare_reports

DENSE, SIMPLE = RewardConfig.stage3_dense(), RewardConfig.stage3_simple()


@dataclass
class Suite:
    """Per-episode metrics of one suite, keyed by (task_id, harness)."""

    rows: dict[tuple[str, str], dict[str, Any]]

    @classmethod
    def load(cls, path: Path) -> Suite:
        rows = {}
        for r in json.loads(path.read_text(encoding="utf-8")).get("results") or []:
            rew, info = r.get("reward") or {}, r.get("info") or {}
            ep = parse_episode_record(r, is_unanswerable=bool(rew.get("is_unanswerable")) or not r.get("gt_files"))
            rows[(str(r["task_id"]), str(r.get("harness_profile", "")))] = {
                "dense": score_episode(ep, DENSE),
                "simple": score_episode(ep, SIMPLE),
                "f1_file": float(rew.get("f1_file", 0.0)),
                "f1_line": float(rew.get("f1_line", 0.0)),
                "gt_read": float(rew.get("gt_spans_read_ratio", 0.0)),
                "submit": float(bool(rew.get("did_submit", True))),
                "abstain": float(bool(rew.get("abstained", False))),
                "malformed": float(rew.get("malformed_calls", 0)),
                "turns": float(info.get("turns_used", rew.get("turns_used", 0))),
                "calls": float(info.get("total_tool_calls", 0)),
                "repo": r.get("repo", "?"),
                "harness": r.get("harness_profile", "?"),
            }
        return cls(rows)

    def mean(self, key: str, keys: list | None = None) -> float:
        vals = [self.rows[k][key] for k in (keys if keys is not None else self.rows)]
        return float(np.mean(vals)) if vals else 0.0

    def __len__(self) -> int:
        return len(self.rows)


def paired_delta(base: Suite, model: Suite, key: str) -> tuple[str, str]:
    """Mean paired difference with its 95% bootstrap CI, and win/loss/tie counts."""
    common = sorted(set(base.rows) & set(model.rows))
    diffs = np.array([model.rows[k][key] - base.rows[k][key] for k in common])
    ci = bootstrap((diffs,), np.mean, n_resamples=10_000, method="percentile", rng=np.random.default_rng(42))
    lo, hi = ci.confidence_interval
    win, loss = int((diffs > 1e-9).sum()), int((diffs < -1e-9).sum())
    return f"{diffs.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]", f"{win}/{loss}/{len(diffs) - win - loss}"


def load(run: Path, suite: str) -> Suite | None:
    path = run / f"{suite}.json"
    return Suite.load(path) if path.exists() else None


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def main_metrics_row(label: str, s: Suite) -> list[str]:
    turns = s.mean("turns")
    return [
        label, str(len(s)), f"{s.mean('dense'):.4f}", f"{s.mean('simple'):.4f}", f"{s.mean('f1_file'):.4f}",
        f"{s.mean('f1_line'):.4f}", f"{s.mean('gt_read'):.4f}", f"{100 * s.mean('submit'):.1f}%",
        f"{100 * s.mean('abstain'):.1f}%", f"{s.mean('malformed'):.3f}", f"{turns:.2f} ({s.mean('calls') / max(turns, 1e-9):.2f})",
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--base", type=Path, required=True, help="evaluate.py results directory of the base model")
    p.add_argument("--model", type=Path, required=True, help="evaluate.py results directory of the trained model")
    args = p.parse_args()
    b_name, m_name = args.base.name, args.model.name
    out: list[str] = [f"# {m_name} vs {b_name}\n"]

    # 1. Full held-out test set
    base, model = load(args.base, "pi_full_test_t15"), load(args.model, "pi_full_test_t15")
    if base and model:
        out.append("## Held-out test set (`pi_full_test_t15`)\n")
        metrics = ["n", "stage3_dense R", "stage3_simple R", "f1_file", "f1_line", "gt_read", "Submit", "Abstain",
                   "Malformed/ep", "Turns (calls/turn)"]
        rb, rm = main_metrics_row(b_name, base), main_metrics_row(m_name, model)
        out.append(table(["Metric", b_name, m_name], [[k, rb[i + 1], rm[i + 1]] for i, k in enumerate(metrics)]))
        out.append(f"\nPaired difference {m_name} - {b_name} (95% bootstrap CI | win/loss/tie):\n")
        out.append(table(["Metric", "Delta [95% CI]", "W/L/T"],
                         [[k, *paired_delta(base, model, k)] for k in ("dense", "simple", "f1_file", "f1_line")]))
        by_repo: dict[str, list] = defaultdict(list)
        for k, r in model.rows.items():
            by_repo[r["repo"]].append(k)
        rows = []
        for repo, keys in sorted(by_repo.items()):
            keys = [k for k in keys if k in base.rows]
            b = "/".join(f"{base.mean(m, keys):.3f}" for m in ("dense", "f1_file", "f1_line"))
            m = "/".join(f"{model.mean(m, keys):.3f}" for m in ("dense", "f1_file", "f1_line"))
            rows.append([repo, str(len(keys)), b, m, f"{model.mean('dense', keys) - base.mean('dense', keys):+.3f}"])
        out.append("\nPer repository (stage3_dense R / f1_file / f1_line):\n")
        out.append(table(["Repo", "n", b_name, m_name, "Delta R"], rows))

        n = len(model)
        f1f, f1l = (np.array([r[k] for r in model.rows.values()]) for k in ("f1_file", "f1_line"))
        sub, abst = (np.array([r[k] for r in model.rows.values()]) for k in ("submit", "abstain"))
        mal = np.array([r["malformed"] for r in model.rows.values()])
        failures = [
            ("Exact file match (f1_file = 1)", int((f1f >= 0.999).sum())),
            ("Wrong files (submitted, not abstained, f1_file = 0)", int(((sub > 0) & (abst == 0) & (f1f == 0)).sum())),
            ("Right file, wrong lines (f1_file > 0, f1_line = 0)", int(((f1f > 0) & (f1l == 0)).sum())),
            ("False abstention", int(abst.sum())),
            ("No submission (turn limit)", int((sub == 0).sum())),
            ("Episodes with a malformed call", int((mal > 0).sum())),
        ]
        out.append(f"\nOutcomes for {m_name} (n={n}):\n")
        out.append(table(["Outcome", "Episodes"], [[k, f"{v} ({100 * v / n:.1f}%)"] for k, v in failures]))

    # 2. Other suites
    rows = []
    for name in (b_name, m_name):
        run = args.base if name == b_name else args.model
        cells = [name]
        for suite, fmt in (
            ("paired_24x7", lambda s: f"{s.mean('dense'):.4f} (f1_file {s.mean('f1_file'):.3f}, f1_line {s.mean('f1_line'):.3f})"),
            ("unans_64", lambda s: f"{100 * s.mean('abstain'):.1f}% (R {s.mean('dense'):.4f})"),
            ("partial_18", lambda s: f"{s.mean('dense'):.4f} / {s.mean('f1_file'):.3f} / {s.mean('f1_line'):.3f}"),
            ("pi_test500_t5", lambda s: f"{s.mean('dense'):.4f} (submit {100 * s.mean('submit'):.1f}%, f1_line {s.mean('f1_line'):.3f})"),
        ):
            s = load(run, suite)
            cells.append(fmt(s) if s else "-")
        rows.append(cells)
    out.append("\n## Other suites\n")
    out.append(table(["Model", "paired_24x7 R (7 harnesses)", "unans_64 abstain (R)", "partial_18 R / f1_file / f1_line",
                      "pi_test500_t5 R (5 turns)"], rows))
    t5b, t5m = load(args.base, "pi_test500_t5"), load(args.model, "pi_test500_t5")
    if t5b and t5m:
        delta, wlt = paired_delta(t5b, t5m, "dense")
        out.append(f"\npi_test500_t5 stage3_dense difference: {delta} (95% CI), W/L/T {wlt}")

    # 3. General capability retention
    cb, cm = args.base / "capability.json", args.model / "capability.json"
    if cb.exists() and cm.exists():
        c = compare_reports(cb, cm)
        o = c["micro_overall"]
        out.append("\n## General capability retention (`capability`, T=0)\n")
        out.append(f"Micro accuracy {o['base_acc']:.2%} -> {o['final_acc']:.2%}, delta {100 * o['delta']:+.2f} pp "
                   f"(95% CI [{100 * o['delta_ci95'][0]:+.2f}, {100 * o['delta_ci95'][1]:+.2f}], exact McNemar p={o['mcnemar_p']:.3f}); "
                   f"4-suite macro {c['macro_4axis_base']:.2%} -> {c['macro_4axis_final']:.2%}; "
                   f"tool-call leaks {c['base_tool_leaks']} -> {c['final_tool_leaks']}; "
                   f"truncated {c['base_truncated_rate']:.2%} -> {c['final_truncated_rate']:.2%}.\n")
        out.append(table(["Suite", "n", b_name, m_name, "Delta", "McNemar p"],
                         [[s, str(v["n"]), f"{v['base_acc']:.1%}", f"{v['final_acc']:.1%}", f"{100 * v['delta']:+.1f} pp",
                           f"{v['mcnemar_p']:.3f}"] for s, v in c["by_suite"].items()]))
    print("\n".join(out))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Draw the figures in README.md and docs/REPORT.md from the published results and pipeline files.

    uv run scripts/download.py --groups dataset pipeline results
    uv run --with matplotlib --with pyarrow scripts/tools/make_figures.py

`data/processed/stats.json` (the dataset funnel) is written by scripts/build_dataset.py; that figure is skipped without it. The training
curves read the run's own metrics from `data/runs/stage3_k2_horizon` (not published) and are skipped without them.
Figures go to docs/figures/. Colors: gray is the base model or context, blue the trained model, orange a
regression or a false "not found".
"""

from __future__ import annotations

import gzip
import json
import math
import random
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))  # run without installing
RES = ROOT / "results"
OUT = ROOT / "docs/figures"

GRAY, LIGHT, BLUE, ORANGE = "#9c9c9c", "#d6d6d6", "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#ececec"
LEGEND = 11  # legend font size of the training-curve figures

# Lato if installed (fonts-lato), else the next available; DejaVu Sans always exists.
plt.rcParams.update({"font.size": 13, "font.family": "sans-serif",
                     "font.sans-serif": ["Lato", "Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
                     "axes.edgecolor": GRID})


def load(model: str, suite: str) -> dict:
    return json.loads((RES / model / f"{suite}.json").read_text())


def frame(title: str, subtitle: str, source: str, size: tuple[float, float] = (9, 5.2), grid: tuple[int, int] = (1, 1),
          **subplot_kw):
    """One figure with a takeaway title and a subtitle. Returns one axis, or an array for a grid. `source` records
    where the data comes from; it stays in the code and is not drawn."""
    fig, axes = plt.subplots(*grid, figsize=size, dpi=150, squeeze=False, **subplot_kw)
    fig.patch.set_facecolor("white")
    lines = subtitle.count("\n") + 1
    fig.text(0.02, 1 - 0.14 / size[1], title, ha="left", va="top", fontsize=15, fontweight="bold", color=TEXT)
    fig.text(0.02, 1 - 0.50 / size[1], subtitle, ha="left", va="top", color=MUTED, fontsize=11.5)
    top = 1 - (0.80 + 0.22 * (lines - 1)) / size[1]
    for ax in axes.flat:
        ax.set_facecolor("white")
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, length=0)
    return fig, (axes[0, 0] if grid == (1, 1) else axes), top


def dodge_gridlines(fig, margin: float = 5) -> None:
    """Shift each value label made by `value_label` right until no vertical gridline runs through it (margin in
    pixels). Runs after the layout is final, since label widths in data units depend on it."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        lo, hi = sorted(ax.get_xlim())
        grid = [ax.transData.transform((x, 0))[0] for x in ax.get_xticks() if lo <= x <= hi]
        for t in ax.texts:
            if not getattr(t, "dodge", False):
                continue
            for _ in range(4):
                box = t.get_window_extent(renderer)
                hit = [g for g in grid if box.x0 - margin < g < box.x1 + margin]
                if not hit:
                    break
                dx, dy = t.xyann
                t.xyann = (dx + (max(hit) + margin + 1 - box.x0) * 72 / fig.dpi, dy)


def value_label(ax, text: str, x: float, y: float, dodge: bool = True) -> None:
    """A label 10 points right of (x, y) on a white box; with `dodge`, `dodge_gridlines` keeps it off the vertical
    gridlines (only where the gridlines are far enough apart for a nearby gap)."""
    t = ax.annotate(text, (x, y), xytext=(10, 0), textcoords="offset points", va="center", ha="left", color=TEXT,
                    fontsize=12, bbox=CLEAR)
    t.dodge = dodge


def save(fig, top: float, name: str, bottom: float = 0.01, left: float | None = None) -> None:
    """`left` pins the left edge of the plot (figure fraction), so figures with different label widths line up."""
    fig.tight_layout(rect=(0, bottom, 1, top))
    if left is not None:
        fig.subplots_adjust(left=left)
    dodge_gridlines(fig)
    path = OUT / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(path.relative_to(ROOT))


def signed(fmt: str, v: float) -> str:
    """Format a signed number with a real minus sign (U+2212), which reads better than a hyphen."""
    return fmt.format(v).replace("-", "\u2212")


# A white box behind a value label, so a gridline never runs through it.
CLEAR = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}
# One x range for the before/after reward charts (per_*.png), so equal gains draw at equal lengths.
REWARD_X = (0.15, 0.62)


def dumbbell(rows: list[tuple[str, float, float]], name: str, title: str, subtitle: str, source: str,
             xlabel: str = "Average reward (0 to 1, higher is better)", fmt: str = "{:+.2f}",
             ends: tuple[str, str] = ("before", "after"), xmax: float | None = None,
             xlim: tuple[float, float] | None = None, dodge: bool = True) -> None:
    """rows: (label, before, after), drawn bottom to top in the given order. `xlim` fixes the x range (with
    two-decimal ticks) so several charts share one scale; otherwise it fits the data. `dodge` moves value labels off
    the gridlines; turn it off where the gridlines are too close together for that."""
    fig, ax, top = frame(title, subtitle, source, size=(9, 1.6 + 0.62 * len(rows)))
    lo = min(min(b, a) for _, b, a in rows)
    hi = max(max(b, a) for _, b, a in rows)
    pad = (hi - lo) * 0.12 + 0.01
    for y, (_, b, a) in enumerate(rows):
        color = BLUE if a >= b else ORANGE
        ax.plot([b, a], [y, y], color=LIGHT, lw=3, zorder=1, solid_capstyle="round")
        ax.scatter(b, y, s=110, color=GRAY, zorder=2, edgecolor="white", linewidth=2)
        ax.scatter(a, y, s=130, color=color, zorder=3, edgecolor="white", linewidth=2)
        value_label(ax, signed(fmt, a - b), max(a, b), y, dodge=dodge)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=TEXT)
    if xlim is not None:
        ax.set_xlim(*xlim)
        ticks = [t / 10 for t in range(math.ceil(xlim[0] * 10), math.floor(xlim[1] * 10) + 1)]
        ax.set_xticks(ticks, [f"{t:.2f}" for t in ticks])
    else:
        ax.set_xlim(lo - pad, xmax if xmax is not None else hi + pad * 2.2)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    _, b, a = rows[-1]
    ax.annotate(ends[0], (b, len(rows) - 1), xytext=(0, 13), textcoords="offset points", ha="center",
                color=MUTED, fontsize=12, bbox=CLEAR)
    ax.annotate(ends[1], (a, len(rows) - 1), xytext=(0, 13), textcoords="offset points", ha="center",
                color=BLUE if a >= b else ORANGE, fontsize=12, fontweight="bold", bbox=CLEAR)
    save(fig, top, name, left=0.24 if xlim is not None else None)  # shared scale: same plot width too


# ---------------------------------------------------------------- README figures


def per_repo() -> None:
    base, step = load("k2_base", "pi_full_test_t15")["by_repo"], load("k2_step90", "pi_full_test_t15")["by_repo"]
    repos = sorted(base, key=lambda r: step[r]["avg_reward"])
    names = {"LMCache/LMCache": "LMCache", "ai-dynamo/nixl": "NIXL", "huggingface/tokenizers": "tokenizers",
             "scikit-learn/scikit-learn": "scikit-learn", "sgl-project/sglang": "SGLang",
             "vllm-project/aibrix": "AIBrix"}  # as the prose writes them
    rows = [(f"{names.get(r, r.split('/')[1])}  ({base[r]['n']})", base[r]["avg_reward"], step[r]["avg_reward"])
            for r in repos]
    dumbbell(rows, "per_repo_score.png", "The trained model scores higher in all 6 unseen repositories",
             "Same 2,530 test questions, before and after training. Count of questions in brackets.",
             "results/k2_{base,step90}/pi_full_test_t15.json (by_repo)", xlim=REWARD_X)


def endings() -> None:
    """How each episode ended: right file named, no right file, false 'not found', out of turns."""
    cats = [("named a right file", BLUE), ("named no right file", GRAY), ('false "not found"', ORANGE),
            ("never answered", LIGHT)]

    def shares(model: str, suite: str) -> list[float]:
        res = load(model, suite)["results"]
        counts = [0, 0, 0, 0]
        for r in res:
            rw = r["reward"]
            if not rw["did_submit"]:
                counts[3] += 1
            elif rw["abstained"]:
                counts[2] += 1
            elif rw["f1_file"] > 0:
                counts[0] += 1
            else:
                counts[1] += 1
        return [c / len(res) for c in counts]

    bars = [("Before, 5 turns", shares("k2_base", "pi_test500_t5")),
            ("After, 5 turns", shares("k2_step90", "pi_test500_t5")),
            ("Before, 15 turns", shares("k2_base", "pi_full_test_t15")),
            ("After, 15 turns", shares("k2_step90", "pi_full_test_t15"))]
    fig, ax, top = frame("The trained model almost always finishes its search",
                         "How each test episode ended. 15 turns: all 2,530 questions. 5 turns: 500 of them, 83-84 per "
                         "repository.",
                         "results/k2_{base,step90}/{pi_full_test_t15,pi_test500_t5}.json", size=(9, 4.6))
    for y, (label, sh) in enumerate(bars):
        left = 0.0
        for (cat, color), v in zip(cats, sh):
            ax.barh(y, v, left=left, color=color, height=0.62, edgecolor="white", linewidth=2)
            if v >= 0.045:
                ink = "white" if color in (BLUE, GRAY, ORANGE) else TEXT
                ax.text(left + v / 2, y, f"{v:.0%}", ha="center", va="center", color=ink, fontsize=11.5,
                        fontweight="bold")
            left += v
    ax.set_yticks(range(len(bars)), [b[0] for b in bars], color=TEXT)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in cats]
    ax.legend(handles, [c for c, _ in cats], loc="upper center", bbox_to_anchor=(0.45, -0.02), ncol=4,
              frameon=False, fontsize=11.5, handlelength=1.2, columnspacing=1.2)
    save(fig, top, "episode_endings.png")


def capability() -> None:
    names = {"gsm8k": "GSM8K (math)", "mmlu": "MMLU (knowledge)", "ifeval": "IFEval (instructions)",
             "humaneval": "HumanEval (code)"}

    def acc(model: str) -> dict[str, float]:
        by = load(model, "capability")["summary"]["by_suite"]
        out = {s: 100 * v["passed"] / v["total"] for s, v in by.items()}
        out["all"] = 100 * sum(v["passed"] for v in by.values()) / sum(v["total"] for v in by.values())
        return out

    b, a = acc("k2_base"), acc("k2_step90")
    order = ["humaneval", "ifeval", "mmlu", "gsm8k"]
    rows = [(names[s], b[s], a[s]) for s in order] + [("All 1,164 prompts", b["all"], a["all"])]
    fig, ax, top = frame("General skills show no measurable change",
                         "Before (gray) and after training (blue, or orange where lower). None is statistically significant.",
                         "results/k2_{base,step90}/capability.json, exact McNemar tests in scripts/report.py",
                         size=(9, 4.6))
    for y, (_, bv, av) in enumerate(rows):
        ax.plot([bv, av], [y, y], color=LIGHT, lw=3, zorder=1)
        ax.scatter(bv, y, s=110, color=GRAY, zorder=2, edgecolor="white", linewidth=2)
        ax.scatter(av, y, s=130, color=BLUE if av >= bv else ORANGE, zorder=3, edgecolor="white", linewidth=2)
        value_label(ax, signed("{:+.1f} pp", av - bv), max(av, bv), y)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=TEXT)
    ax.set_xlim(78, 100)
    ax.set_xticks(range(80, 101, 5))
    ax.set_xlabel("Accuracy (%)", color=MUTED)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.axhline(len(rows) - 1.5, color=GRID, lw=1)
    save(fig, top, "capability.png")


def example_timeline() -> None:
    """Turn-by-turn strip for task LMCache__LMCache-5803, pi format, both models."""
    task = "LMCache__LMCache-5803"
    kinds = {"answer": ("opened an answer file", BLUE), "other": ("opened other files", GRAY),
             "search": ("searched or listed only", LIGHT)}
    fig, ax, top = frame("On one question, the trained model reaches the answer on turn 2",
                         "Each square is one turn of the LMCache example question, in the pi format.",
                         "results/k2_{base,step90}/paired_24x7.json, task LMCache__LMCache-5803, pi format",
                         size=(9, 3.4))
    for y, model in enumerate(["k2_base", "k2_step90"]):
        ep = next(r for r in load(model, "paired_24x7")["results"]
                  if r["task_id"] == task and r["harness_profile"] == "pi")
        gt = set(ep["gt_files"])
        turns = [m for m in ep["transcript"] if m["role"] == "assistant"]
        for t, msg in enumerate(turns):
            calls = [c["function"] for c in msg.get("tool_calls") or []]
            names = [c["name"] for c in calls]
            if "submit_spans" in names:
                ax.scatter(t, y, marker="*", s=420, color=BLUE, zorder=3)
                continue
            reads = [json.loads(c["arguments"]).get("path", "") for c in calls if c["name"] == "read"]
            kind = "answer" if any(p in gt for p in reads) else "other" if reads else "search"
            ax.add_patch(plt.Rectangle((t - 0.42, y - 0.32), 0.84, 0.64, color=kinds[kind][1], lw=0))
        end = f"submitted, reward {ep['reward']['total_reward']:.2f}" if ep["reward"]["did_submit"] \
            else "turns ran out, reward 0"
        ax.text(15.0, y, end, va="center", color=TEXT, fontsize=12)
    ax.set_yticks([0, 1], ["Before", "After"], color=TEXT)
    ax.set_xticks(range(15), [str(i + 1) for i in range(15)], color=MUTED, fontsize=11)
    ax.set_xlim(-0.6, 19.5)
    ax.set_ylim(1.6, -0.6)
    ax.set_xlabel("Turn", color=MUTED)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in kinds.values()]
    handles.append(plt.Line2D([], [], marker="*", color=BLUE, lw=0, markersize=15))
    fig.legend(handles, [k for k, _ in kinds.values()] + ["submitted"], loc="lower center",
               bbox_to_anchor=(0.45, 0.075), ncol=4, frameon=False, fontsize=11, handlelength=1.2)
    save(fig, top, "example_timeline.png", bottom=0.2)


# ---------------------------------------------------------------- REPORT figures


def breakdown(key: str, name: str, title: str, label: Callable[[str], str], min_n: int = 50,
              suite: str = "pi_full_test_t15") -> None:
    base, step = load("k2_base", suite)[key], load("k2_step90", suite)[key]
    keys = sorted((k for k in step if step[k]["n"] >= min_n), key=lambda k: step[k]["avg_reward"] - base[k]["avg_reward"])
    rows = [(f"{label(k)}  ({step[k]['n']})", base[k]["avg_reward"], step[k]["avg_reward"]) for k in keys]
    subtitle = ("Same questions, before and after training, sorted by gain. Count in brackets."
                if suite != "paired_24x7" else "The same 24 test questions in each format. Small samples: no error bars.")
    dumbbell(rows, name, title, subtitle, f"results/k2_{{base,step90}}/{suite}.json ({key})", xlim=REWARD_X)


def per_language() -> None:
    breakdown("by_language", "per_language.png", "Every language with 50+ test questions improves",
              lambda k: {"cpp": "C++", "c": "C", "yaml": "YAML"}.get(k, k.capitalize()))


def per_style() -> None:
    breakdown("by_query_style", "per_style.png", "All six question styles improve, and hand-offs gain most",
              lambda k: k.removeprefix("query_"))


def per_harness() -> None:
    breakdown("by_harness", "per_harness.png", "Six of seven agent formats improve, but hermes gets worse",
              lambda k: k, min_n=1, suite="paired_24x7")


def gain_spread() -> None:
    base = {r["task_id"]: r["reward"]["total_reward"] for r in load("k2_base", "pi_full_test_t15")["results"]}
    diffs = [r["reward"]["total_reward"] - base[r["task_id"]] for r in load("k2_step90", "pi_full_test_t15")["results"]]
    eps = 1e-9
    wins, losses = sum(d > eps for d in diffs), sum(d < -eps for d in diffs)
    ties = len(diffs) - wins - losses
    fig, ax, top = frame("The gain is an average over many wins and many losses",
                         "Per-question change in reward, trained minus base, over all 2,530 test questions.",
                         "results/k2_{base,step90}/pi_full_test_t15.json", size=(9, 4.8))
    edges = [i / 10 for i in range(-10, 11)]
    pos = [d for d in diffs if d > eps]
    neg = [d for d in diffs if d < -eps]
    ax.hist(neg, bins=edges, color=ORANGE, edgecolor="white", linewidth=1.5)
    ax.hist(pos, bins=edges, color=BLUE, edgecolor="white", linewidth=1.5)
    ax.bar(0, ties, width=0.035, color=GRAY)
    ax.text(0.03, ties, f"no change: {ties:,}", ha="left", va="bottom", color=TEXT, fontsize=12)
    ymax = max(ties, 1) * 1.15
    ax.text(0.55, ymax * 0.55, f"better: {wins:,}", color=BLUE, fontsize=13, fontweight="bold")
    ax.text(-0.95, ymax * 0.55, f"worse: {losses:,}", color=ORANGE, fontsize=13, fontweight="bold")
    ax.set_xlim(-1.06, 1.06)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Change in reward on one question", color=MUTED)
    ax.set_ylabel("Questions", color=MUTED)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    save(fig, top, "gain_spread.png")


def funnel() -> None:
    stats = ROOT / "data/processed/stats.json"
    if not stats.exists():
        print("skip dataset_funnel.png (no data/processed/stats.json)")
        return
    s = json.loads(stats.read_text())
    teacher = [json.loads(line) for line in (ROOT / "data/rollouts/teacher_train.jsonl").open()]
    found = sum(1 for r in teacher if (r.get("reward") or r).get("f1_file", 0) > 0)
    tiers = sum(1 for _ in (ROOT / "data/tiers.jsonl").open())
    rl = pq.read_table(ROOT / "data/rl/train.parquet").num_rows
    splits = {sp: pq.read_table(ROOT / f"data/dataset/{sp}.parquet", columns=["repo"]).num_rows
              for sp in ("train", "validation", "test")}
    rows = [
        ("Merged PRs collected", s["total_raw_prs"], GRAY),
        ("Kept as tasks", s["total_kept"], GRAY),
        ("  Test split (6 held-out repos)", splits["test"], BLUE),
        ("  Validation split", splits["validation"], GRAY),
        ("  Training split", splits["train"], GRAY),
        ("Teacher attempted", len(teacher), GRAY),
        ("Teacher found an answer file", found, GRAY),
        ("Survived audit, tiered", tiers, GRAY),
        ("RL training set (+420 unanswerable)", rl, BLUE),
    ]
    fig, ax, top = frame("From 41,693 pull requests to 3,437 training tasks",
                         "Each bar is a stage of the data pipeline, from build_dataset.py to build_rl_dataset.py.\n"
                         "Blue: the test set and the RL training set.",
                         "data/processed/stats.json, data/dataset, data/rollouts, data/tiers.jsonl, data/rl",
                         size=(9, 5.4))
    for y, (label, n, color) in enumerate(rows):
        ax.barh(y, n, color=color, height=0.66)
        ax.text(n + 400, y, f"{n:,}", va="center", color=TEXT, fontsize=12)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, s["total_raw_prs"] * 1.15)
    ax.set_xticks([])
    save(fig, top, "dataset_funnel.png")


def curriculum() -> None:
    cfg = yaml.safe_load((ROOT / "configs/train/k2_horizon_3p7b_lora64.yaml").read_text())
    phases = cfg["trainer"]["v1"]["sampler"]["sampler_kwargs"]["curriculum"]["phases"]
    tiers = [("easy", "#a8cdf5"), ("medium", "#5b9fe8"), ("hard", BLUE), ("unans", ORANGE)]
    label = {"easy": "easy", "medium": "medium", "hard": "hard", "unans": "unanswerable"}
    fig, ax, top = frame("The training mix gets harder in three phases",
                         "Share of each step's 16 tasks drawn from each difficulty tier.",
                         "configs/train/k2_horizon_3p7b_lora64.yaml (curriculum.phases)", size=(9, 4.2))
    start = 1
    for ph in phases:
        end = ph["max_step"] or cfg["trainer"]["total_training_steps"]
        bottom = 0.0
        for tier, color in tiers:
            w = ph["weights"].get(tier, 0.0)
            if w:
                ax.bar(start - 0.5, w, width=end - start + 1, bottom=bottom, align="edge", color=color,
                       edgecolor="white", linewidth=2)
                ax.text((start + end) / 2, bottom + w / 2, f"{label[tier]} {w * 100:g}%", ha="center", va="center",
                        color="white" if tier in ("hard", "unans", "medium") else TEXT, fontsize=11)
                bottom += w
        start = end + 1
    ax.set_xlim(0.5, cfg["trainer"]["total_training_steps"] + 0.5)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([1, 25, 60, 90])
    ax.set_xlabel("Training step", color=MUTED)
    save(fig, top, "curriculum.png")


def frontier() -> None:
    """Reward on the 2,530-task test, pi format, 15 turns. gpt-6-luna is from an earlier run (docs/RESULTS.md)."""
    rows = [("Base model", load("k2_base", "pi_full_test_t15")["overall"]["avg_reward"], GRAY),
            ("Trained (step 90)", load("k2_step90", "pi_full_test_t15")["overall"]["avg_reward"], BLUE),
            ("gpt-6-luna", 0.5099, GRAY)]
    fig, ax, top = frame("Training closes about 40% of the gap to a commercial model",
                         "Average reward on all 2,530 test questions, pi format, 15 turns. gpt-6-luna's number comes\n"
                         "from an earlier, unpublished run.",
                         "results/*/pi_full_test_t15.json, gpt-6-luna from an earlier, unpublished run (docs/RESULTS.md)",
                         size=(9, 3.4))
    for y, (label, v, color) in enumerate(rows):
        ax.barh(y, v, color=color, height=0.6)
        ax.text(v + 0.006, y, f"{v:.3f}", va="center", color=TEXT, fontsize=12)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.6)
    ax.set_xlabel("Average reward (0 to 1)", color=MUTED)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    save(fig, top, "frontier.png")


def metrics_overview() -> None:
    base, step = load("k2_base", "pi_full_test_t15")["overall"], load("k2_step90", "pi_full_test_t15")["overall"]
    keys = [("avg_gt_spans_read", "Answer spans read"), ("avg_f1_line", "Line F1"), ("avg_f1_span_hit", "Span-hit F1"),
            ("avg_file_recall", "File recall"), ("avg_file_precision", "File precision"), ("avg_f1_file", "File F1"),
            ("avg_reward", "Reward (stage3_dense)")]
    rows = [(label, base[k], step[k]) for k, label in keys]
    dumbbell(rows, "metrics_overview.png", "Every localization metric improves",
             "All 2,530 test questions, pi format, 15 turns. Each metric runs from 0 to 1.",
             "results/k2_{base,step90}/pi_full_test_t15.json (overall)", xlabel="Score (0 to 1)", fmt="{:+.3f}")


def finish_by_turn() -> None:
    fig, ax, top = frame("Both models answer late, but the trained one rarely stalls",
                         "Share of the 2,530 test episodes that have submitted (or abstained) by each turn.",
                         "results/k2_{base,step90}/pi_full_test_t15.json (info.turns_used, reward.did_submit)",
                         size=(9, 4.8))
    for model, color, label in [("k2_base", GRAY, "Before"), ("k2_step90", BLUE, "After")]:
        res = load(model, "pi_full_test_t15")["results"]
        done, ys = 0, []
        for t in range(1, 16):
            done += sum(1 for r in res if r["reward"]["did_submit"] and r["info"]["turns_used"] == t)
            ys.append(done / len(res))
        ax.plot(range(1, 16), ys, color=color, lw=2.5)
        ax.scatter([14, 15], ys[13:15], color=color, s=60, zorder=3, edgecolor="white", linewidth=1.5)
        ax.text(15.25, ys[14], f"{label}: {ys[14]:.0%}", va="center", color=color, fontsize=12, fontweight="bold")
        ax.text(13.8, ys[13] + 0.035, f"{ys[13]:.0%}", ha="right", va="bottom", color=color, fontsize=11.5)
    ax.set_xlim(0.5, 17.6)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(range(1, 16))
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Turn", color=MUTED)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    save(fig, top, "finish_by_turn.png")


def per_answer_files() -> None:
    def by_files(model: str) -> dict[int, list[float]]:
        out: dict[int, list[float]] = {}
        for r in load(model, "pi_full_test_t15")["results"]:
            out.setdefault(min(len(r["gt_files"]), 4), []).append(r["reward"]["total_reward"])
        return out

    b, a = by_files("k2_base"), by_files("k2_step90")
    label = {1: "1 file", 2: "2 files", 3: "3 files", 4: "4-6 files"}
    rows = [(f"{label[k]}  ({len(b[k])})", sum(b[k]) / len(b[k]), sum(a[k]) / len(a[k])) for k in (4, 3, 2, 1)]
    dumbbell(rows, "per_answer_files.png", "Harder questions score lower, but all of them improve",
             "Reward by number of files in the answer key. Count of test questions in brackets.",
             "results/k2_{base,step90}/pi_full_test_t15.json (gt_files)", xlim=REWARD_X)


# ---------------------------------------------------------------- training curves

RUN = ROOT / "data/runs/stage3_k2_horizon"
PHASES = [(1, 25, "easy"), (26, 60, "+ medium"), (61, 120, "+ hard")]


def k2_run() -> dict | None:
    """Per-step training metrics and validation points of the K2 run, main lineage plus the rolled-back first try at
    steps 91-100. See data/runs/stage3_k2_horizon/README.md for where each step comes from."""
    if not (RUN / "train_trajectory_1_120_clean.jsonl").exists():
        print(f"skip training curves (no {RUN.relative_to(ROOT)}/train_trajectory_1_120_clean.jsonl)")
        return None
    train = {r["step"]: r for r in map(json.loads, (RUN / "train_trajectory_1_120_clean.jsonl").open())}
    beh = {r["step"]: r for r in map(json.loads, (RUN / "behavior_summary.jsonl").open())}
    for s in [*range(71, 91), *range(101, 121)]:  # the analyzer's own rows, which also carry the no-submit rate
        assert abs(train[s]["combined_reward"] - beh[s]["reward"]) < 1e-3, s
        train[s].setdefault("no_submit_rate", beh[s]["timeout_rate"])
    # behavior_summary.jsonl kept the first try's rows for 91-100: the rerun only appended from step 101.
    first = {s: {**beh[s], "combined_reward": beh[s]["reward"], "no_submit_rate": beh[s]["timeout_rate"]}
             for s in range(91, 101)}
    val = json.loads((RUN / "val_trajectory_0_120.json").read_text())["points"]
    return {"train": train, "first": first, "val": val}


def smooth(xs: list[int], ys: list[float], half: int = 2) -> list[float]:
    """Centered moving average, left blank (NaN) where the full window is not available."""
    by = dict(zip(xs, ys, strict=True))
    win = range(-half, half + 1)
    return [sum(by[x + d] for d in win) / len(win) if all(x + d in by for d in win) else float("nan") for x in xs]


def phase_bands(ax, label: bool) -> None:
    for i, (a, b, name) in enumerate(PHASES):
        if i % 2:
            ax.axvspan(a - 0.5, b + 0.5, color="#f5f5f5", zorder=0, linewidth=0)
        if label:
            ax.text((a + min(b, 90)) / 2, 1.0, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    color=MUTED, fontsize=10)
    ax.axvline(90, color=GRAY, lw=1, ls=(0, (2, 2)), zorder=1)


def train_lines(ax, run: dict, key: str, scale: float = 1.0) -> None:
    """Main lineage: blue up to the released step 90, gray after; the rolled-back first try at 91-100 in orange."""
    pts = sorted((s, r[key] * scale) for s, r in run["train"].items() if r.get(key) is not None)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    sm = smooth(xs, ys)
    for lo, hi, color, label in [(1, 90, BLUE, "Main run, steps 1-90 (released at 90)"),
                                 (90, 120, GRAY, "Steps 91-120, continued with KL loss 0.025")]:
        idx = [i for i, x in enumerate(xs) if lo <= x <= hi]
        ax.scatter([xs[i] for i in idx], [ys[i] for i in idx], s=10, color=color, alpha=0.3, linewidth=0, zorder=2)
        ax.plot([xs[i] for i in idx], [sm[i] for i in idx], color=color, lw=2.2, zorder=3, label=label)
    fx = sorted(s for s, r in run["first"].items() if key in r)
    fy = [run["first"][s][key] * scale for s in fx]
    ax.scatter(fx, fy, s=10, color=ORANGE, alpha=0.35, linewidth=0, zorder=2)
    ax.plot(fx, smooth(fx, fy), color=ORANGE, lw=2.2, zorder=3, label="Steps 91-100, first try (rolled back)")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 121)


def val_paired_diffs() -> None:
    """Paired difference of step 90 to the other saved validation runs, over the same answerable tasks (for the docs)."""
    def per_task(name: str) -> dict[str, float]:
        tasks: dict[str, list[float]] = {}
        with gzip.open(RUN / f"val_generations/{name}.jsonl.gz", "rt") as f:
            for r in map(json.loads, f):
                if not float(r["is_unanswerable"]):
                    tasks.setdefault(r["gts"] + r["input"], []).append(float(r["score"]))
        return {k: sum(v) / len(v) for k, v in tasks.items()}

    rng = random.Random(42)
    ref = per_task("90")
    for name in ["80", "100", "100_kl025", "110", "120"]:
        other = per_task(name)
        diffs = [ref[k] - other[k] for k in ref]
        boots = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(10_000))
        print(f"  val: step 90 minus {name}: {sum(diffs) / len(diffs):+.3f} [{boots[250]:+.3f}, {boots[9750]:+.3f}]"
              f" over {len(diffs)} tasks")


def training_curve() -> None:
    run = k2_run()
    if run is None:
        return
    val_paired_diffs()
    fig, axes, top = frame(
        "Validation reward rose early and was flat after step 50",
        "Top: reward on each step's 128 training episodes, with a 5-step average. The tasks get harder in\n"
        "each phase, so it is not comparable across phases. Bottom: validation reward on the same 98\n"
        "answerable tasks, 4 tries each.",
        "data/runs/stage3_k2_horizon (train_trajectory_1_120_clean.jsonl, behavior_summary.jsonl, "
        "val_trajectory_0_120.json)", size=(9, 8.6), grid=(2, 1), sharex=True,
        gridspec_kw={"height_ratios": [1.1, 1]})
    up, low = axes[0, 0], axes[1, 0]
    phase_bands(up, label=True)
    train_lines(up, run, "combined_reward")
    up.set_ylabel("Training reward", color=MUTED)
    up.set_ylim(0.2, 0.75)

    phase_bands(low, label=False)
    main = sorted((p["step"], p["ans_mean4"]) for p in run["val"] if p["branch"] == "main_lineage")
    for lo, hi, color in [(90, 120, GRAY), (0, 90, BLUE)]:
        seg = [(s, v) for s, v in main if lo <= s <= hi]
        low.plot([s for s, _ in seg], [v for _, v in seg], color=color, lw=2.2, zorder=3)
        dots = [(s, v) for s, v in seg if s > 90 or hi == 90]  # step 90 is drawn blue, with the run that made it
        low.scatter([s for s, _ in dots], [v for _, v in dots], s=50, color=color, edgecolor="white", linewidth=1.5,
                    zorder=4)
    for s, v in main:
        if s in (10, 50):
            low.annotate(f"{v:.3f}", (s, v), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=10.5,
                         color=TEXT)
        elif s == 90:  # right of the dashed step-90 line, not on it
            low.annotate(f"{v:.3f}", (s, v), xytext=(6, 7), textcoords="offset points", ha="left", fontsize=10.5,
                         color=TEXT, fontweight="bold")
        elif s == 0:
            low.annotate(f"{v:.3f}", (s, v), xytext=(9, -1), textcoords="offset points", ha="left", va="center",
                         fontsize=10.5, color=TEXT)
            low.annotate("step 0 is the base model. Its validation used an fp8 KV cache, later ones bf16", (s, v),
                         xytext=(48, -1), textcoords="offset points", ha="left", va="center", fontsize=10,
                         color=MUTED)
    gone = [(p["step"], p["ans_mean4"]) for p in run["val"] if p["branch"] != "main_lineage"]
    low.scatter([s for s, _ in gone], [v for _, v in gone], s=50, facecolor="white", edgecolor=ORANGE, linewidth=1.8,
                zorder=4, label="Validation of rolled-back branches (steps "
                + ", ".join(str(s) for s, _ in sorted(gone)) + ")")
    low.grid(axis="y", color=GRID)
    low.set_axisbelow(True)
    low.set_ylim(0.14, 0.35)
    low.set_ylabel("Validation reward", color=MUTED)
    low.set_xlabel("Training step", color=MUTED)
    low.set_xticks([0, 10, 25, 40, 60, 70, 90, 120])
    low.set_xlim(-4, 122)  # room for the step-0 marker
    handles, labels = up.get_legend_handles_labels()
    h2, l2 = low.get_legend_handles_labels()
    fig.legend(handles + h2, labels + l2, loc="lower center", ncol=2, frameon=False, fontsize=LEGEND,
               bbox_to_anchor=(0.5, 0.03))
    save(fig, top, "training_curve.png", bottom=0.1)


def training_behavior() -> None:
    run = k2_run()
    if run is None:
        return
    panels = [("ans_f1_file", "File F1 (answerable tasks)", 1.0, (0.2, 0.9)),
              ("ans_f1_line", "Line F1 (answerable tasks)", 1.0, (0.0, 0.5)),
              ("malformed_calls", "Malformed tool calls per episode", 1.0, (0.0, 0.45)),
              ("no_submit_rate", "Episodes that never submitted (%)", 100.0, (0.0, 40.0))]
    fig, axes, top = frame(
        "In training, episodes with no answer fell from 29% (steps 1-5) to 2% (41-59)",
        "Per-step training rollouts, 128 episodes each, 5-step average. Shading marks the curriculum phases.\n"
        "F1 held as the tasks got harder. Malformed calls and no-submit rates are missing for steps 60-70,\n"
        "all four for the rerun's 91-100.",
        "data/runs/stage3_k2_horizon (train_trajectory_1_120_clean.jsonl, behavior_summary.jsonl)",
        size=(9, 7.8), grid=(2, 2), sharex=True)
    for ax, (key, label, scale, ylim) in zip(axes.flat, panels, strict=True):
        phase_bands(ax, label=False)
        train_lines(ax, run, key, scale)
        ax.set_title(label, loc="left", fontsize=12, color=TEXT)
        ax.set_ylim(*ylim)
        if key == "ans_f1_file":  # start on a labelled tick below the data
            ax.set_yticks([0.2, 0.4, 0.6, 0.8])
        ax.set_xticks([1, 25, 60, 90, 120])
    for ax in axes[1]:
        ax.set_xlabel("Training step", color=MUTED)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=LEGEND,
               bbox_to_anchor=(0.5, 0.03))
    save(fig, top, "training_behavior.png", bottom=0.11)


def k2_branch(name: str) -> dict[int, dict] | None:
    path = RUN / name
    return {r["step"]: r for r in map(json.loads, path.open())} if path.exists() else None


def k2_collapse() -> None:
    """Steps 1-28 of the first K2 try (fp8 KV cache, no KL loss, lr 5e-5) against the restart from step 10."""
    run, fp8 = k2_run(), k2_branch("train_collapse_steps1_28.jsonl")
    if run is None or fp8 is None:
        print("skip k2_collapse.png (no train_collapse_steps1_28.jsonl)")
        return
    main = run["train"]
    fig, axes, top = frame("The first K2 run fell apart after step 15, but the restart from step 10 did not",
                           "Per-step training episodes (128 each). Orange: fp8 KV cache, no KL loss, learning rate 5e-5.\n"
                           "Blue: restarted from step 10 with a bf16 cache, the mismatch correction, KL loss 0.01 and\n"
                           "learning rate 2.5e-5. Both still on easy tasks.",
                           "data/runs/stage3_k2_horizon/{train_collapse_steps1_28,train_trajectory_1_120_clean}.jsonl",
                           size=(9, 7.6), grid=(2, 2), sharex=True)
    panels = [("Answerable training reward", "ans_reward", "ans_reward", 1, (0.2, 0.75)),
              ("Episodes that never submitted (%)", "timeout_rate", "no_submit_rate", 100, (0, 40)),
              ("Answerable file F1", "ans_f1_file", "ans_f1_file", 1, (0.2, 0.9))]
    for ax, (title, kf, km, scale, ylim) in zip(axes.flat, panels, strict=False):
        root = [(s, fp8[s][kf] * scale) for s in range(1, 11)]
        bad = [(s, fp8[s][kf] * scale) for s in range(10, 29) if fp8[s].get(kf) is not None]
        good = [(s, main[s][km] * scale) for s in range(10, 29)]
        for pts, color, label in [(root, GRAY, "Steps 1-10, shared"), (bad, ORANGE, "fp8 cache, no KL (rolled back)"),
                                  (good, BLUE, "Restart from step 10 (kept)")]:
            ax.plot(*zip(*pts, strict=True), color=color, lw=2, marker="o", markersize=4, label=label)
        ax.set_title(title, loc="left", color=TEXT, fontsize=12)
        ax.set_ylim(*ylim)
        if kf == "ans_f1_file":  # start on a labelled tick below the data
            ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax = axes[1, 1]
    audit = [(s, fp8[s]["unknown_tools_count"]) for s in sorted(fp8) if "unknown_tools_count" in fp8[s]]
    ax.bar([s for s, _ in audit], [n for _, n in audit], color=ORANGE, width=0.7)
    for s, n in audit:
        ax.text(s, n + 0.8, str(n), ha="center", color=TEXT, fontsize=10)
    ax.set_title("Calls to tools that don't exist, per 128 episodes\n(fp8 branch, audited steps only)", loc="left",
                 color=TEXT, fontsize=12)
    ax.set_ylim(0, 45)
    for ax in axes.flat:
        ax.axvline(10, color=GRAY, lw=1, ls=(0, (2, 2)), zorder=1)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.2, 28.5)  # x padding and tick padding keep the "1" clear of the "0" on the y axis
        ax.set_xticks([1, 5, 10, 15, 20, 25, 28])
        ax.tick_params(axis="x", pad=8)
        ax.tick_params(axis="y", pad=6)
    for ax in axes[1]:
        ax.set_xlabel("Training step", color=MUTED)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=LEGEND, bbox_to_anchor=(0.5, 0.0))
    save(fig, top, "k2_collapse.png", bottom=0.06)


def k2_temperature() -> None:
    """Rollout perplexity on the steps where veRL logged it: sampling at temperature 1.0 (steps 11-59) against the
    rollback to 0.7 from step 41."""
    run, hot = k2_run(), k2_branch("train_entropy_spike_T1_steps41_59.jsonl")
    if run is None or hot is None:
        print("skip k2_temperature.png (no train_entropy_spike_T1_steps41_59.jsonl)")
        return
    main = run["train"]
    early = [(s, main[s]["rollout_ppl"]) for s in range(11, 41) if main[s].get("rollout_ppl")]
    spike = [(40, main[40]["rollout_ppl"])] + [(s, hot[s]["rollout_ppl"]) for s in range(41, 60)
                                                if hot[s].get("rollout_ppl")]
    cool = [(40, main[40]["rollout_ppl"])] + [(s, main[s]["rollout_ppl"]) for s in range(41, 71)
                                               if main[s].get("rollout_ppl")]
    fig, ax, top = frame("At temperature 1.0 the samples drifted into junk, but at 0.7 they stayed steady",
                         "Perplexity of the model's own training samples (log scale), on the steps where it was logged. "
                         "Labels:\nshare of rollouts with word salad. Both branches start from step 40.",
                         "data/runs/stage3_k2_horizon/{train_trajectory_1_120_clean,train_entropy_spike_T1_steps41_59}"
                         ".jsonl", size=(9, 5.2))
    for pts, color, label in [(early, GRAY, "Temperature 1.0, steps 11-40 (kept)"),
                              (spike, ORANGE, "Temperature 1.0, steps 41-59 (rolled back)"),
                              (cool, BLUE, "Temperature 0.7 from step 41 (kept)")]:
        ax.plot(*zip(*pts, strict=True), color=color, lw=2, marker="o", markersize=4.5, label=label)
    for s in (45, 54, 59):
        rate = hot[s]["multilingual_gibberish_rate"]
        ax.annotate(f"{rate:.0%}", (s, hot[s]["rollout_ppl"]), xytext=(-6, 8), textcoords="offset points",
                    ha="right", color=TEXT, fontsize=10.5)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_ylim(1, 130)
    ax.set_xlim(9, 71)
    ax.set_xticks([11, 20, 30, 40, 50, 59, 70])
    ax.axvline(40, color=GRAY, lw=1, ls=(0, (2, 2)), zorder=1)
    ax.set_xlabel("Training step", color=MUTED)
    ax.set_ylabel("Rollout perplexity", color=MUTED)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=LEGEND)
    save(fig, top, "k2_temperature.png")


def model_switch() -> None:
    """Gemma and K2 test runs rescored with the training reward. Older Gemma records lack two read fields; replay
    falls back to the episode-wide read ratio, which can only raise their score."""
    from mle_grep_env.replay import replay_eval_file
    from mle_grep_env.reward import RewardConfig

    runs = [("Gemma-4-E4B, untrained", "base_gemma4_e4b", LIGHT),
            ("Gemma, distilled + RL (LoRA, step 80)", "gemma4_lora64_step80", LIGHT),
            ("Gemma, RL full fine-tune (step 90)", "gemma4_e4b_step90", LIGHT),
            ("K2-Horizon-3.7B, untrained", "k2_base", GRAY),
            ("K2-Horizon-3.7B, trained (step 90)", "k2_step90", BLUE)]
    paths = [ROOT / f"data/eval/{f}_pi_full_test_t15.jsonl" for _, f, _ in runs]
    if not all(p.exists() for p in paths):
        print("skip model_switch.png (no data/eval/*_pi_full_test_t15.jsonl)")
        return
    cfg = RewardConfig.stage3_dense()
    vals = [sum(sc) / len(sc) for sc in (replay_eval_file(p, cfg) for p in paths)]
    fig, ax, top = frame("The untrained K2 model already beat the best trained Gemma",
                         "Same 2,530 test questions, pi format, 15 turns, all scored with the training reward.",
                         "data/eval/*_pi_full_test_t15.jsonl rescored with stage3_dense (src/mle_grep_env/replay.py)",
                         size=(9, 3.9))
    for y, ((label, _, color), v) in enumerate(zip(runs, vals, strict=True)):
        ax.barh(y, v, color=color, height=0.62)
        ax.text(v + 0.005, y, f"{v:.3f}", va="center", color=TEXT, fontsize=12)
    ax.set_yticks(range(len(runs)), [r[0] for r in runs], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.5)
    ax.set_xlabel("Average reward (0 to 1)", color=MUTED)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    save(fig, top, "model_switch.png")


# ---------------------------------------------------------------- history figures (REPORT §5 and §11)

# Strongest searcher first (by file F1 on the test set). Commercial models ran 5 turns, Gemma 15. Gemma labels match
# model_switch(); the LoRA step-80 run is the trained Stage 2b model.
AUDIT_MODELS = [("gpt-6.2-sol", "gpt-6.2-sol_pi_full_test"), ("gpt-6.1-terra", "gpt-6.1-terra_pi_full_test"),
                ("gpt-6-luna", "gpt-6-luna_pi_full_test"),
                ("Gemma, RL full fine-tune (step 90)", "gemma4_e4b_step90_pi_full_test_t15"),
                ("Gemma, distilled + RL (LoRA, step 80)", "gemma4_lora64_step80_pi_full_test_t15"),
                ("Gemma-4-E4B, untrained", "base_gemma4_e4b_pi_full_test_t15")]
# The two 26-setting rewards no longer exist in src/. These means come from the offline auditor as it was before
# the cleanup (the unpublished scripts/optimize_reward_offline.py, candidates "Old_Stage2b_Init" and
# "Stage2b_FIX_B", score_episode(..., impute_missing_conf=True)) on the same six files as AUDIT_MODELS.
OLD_REWARDS = {"First calibrated reward (26 settings)": [-0.245, -0.192, 0.089, -0.121, -0.131, -0.183],
               "Softened (trained Gemma Stage 2b)": [0.105, 0.164, 0.292, 0.129, 0.061, 0.024]}


def audit_paths() -> list[Path] | None:
    paths = [ROOT / f"data/eval/{f}.jsonl" for _, f in AUDIT_MODELS]
    return paths if all(p.exists() for p in paths) else None


def reward_ranking() -> None:
    from mle_grep_env.replay import replay_eval_file
    from mle_grep_env.reward import RewardConfig

    if (paths := audit_paths()) is None:
        print("skip reward_ranking.png (no data/eval transcripts)")
        return
    final = [sum(s) / len(s) for s in (replay_eval_file(p, RewardConfig.stage3_simple()) for p in paths)]
    panels = [*OLD_REWARDS.items(), ("Final (stage3_simple)", final)]
    fig, axes, top = frame("The calibrated reward ranked the best searcher near the bottom",
                           "Mean reward of six models on the same 2,530 test questions, rescored offline under three "
                           "rewards.\nModels run from the strongest searcher (top) to the weakest. The number after "
                           "each bar is its rank.",
                           "data/eval/*_pi_full_test*.jsonl, 26-setting rewards from an earlier version of the auditor, "
                           "final from src/mle_grep_env/replay.py",
                           size=(9, 5.6), grid=(1, 3), sharey=True, sharex=True)
    # One x scale for all three panels, so bar lengths compare across rewards; the right part holds the labels.
    lo = min(0.0, *(v for _, vals in panels for v in vals))
    hi = max(v for _, vals in panels for v in vals)
    ticks = [t / 10 for t in range(math.floor(lo * 5) * 2, math.floor(hi * 5) * 2 + 1, 2)]
    for ax, (name, vals) in zip(axes[0], panels, strict=True):
        rank = {i: r + 1 for r, i in enumerate(sorted(range(len(vals)), key=lambda i: -vals[i]))}
        for y, v in enumerate(vals):
            color = BLUE if y == 0 else GRAY if y < 3 else LIGHT
            ax.barh(y, v, color=color, height=0.62)
            ax.annotate(f"{signed('{:+.3f}', v)} ({rank[y]})", (max(v, 0), y), xytext=(4, 0),
                        textcoords="offset points", va="center", ha="left", color=TEXT, fontsize=10.5, bbox=CLEAR)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(textwrap.fill(name, 22), loc="left", color=TEXT, fontsize=12)
        ax.set_xticks(ticks, [signed("{:.1f}", t) if t else "0" for t in ticks], fontsize=10.5)
    axes[0, 0].set_xlim(lo - 0.03, hi + 0.42)
    axes[0, 1].set_xlabel("Mean reward under each reward function", color=MUTED)
    axes[0, 0].set_yticks(range(len(AUDIT_MODELS)), [m.replace(" (", "\n(") for m, _ in AUDIT_MODELS], color=TEXT,
                          fontsize=12)
    axes[0, 0].invert_yaxis()
    save(fig, top, "reward_ranking.png")


def stage2b_timidity() -> None:
    path = ROOT / "data/runs/stage2b_v3/metrics_steps_0_80.jsonl"
    if not path.exists():
        print("skip stage2b_timidity.png (no data/runs/stage2b_v3)")
        return
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    pts = [(r["step"], r["val-aux/mle_grep_ans/abstained/mean@1"] * 100, r["val-aux/mle_grep_ans/f1_file/mean@1"])
           for r in rows if "val-aux/mle_grep_ans/abstained/mean@1" in r]
    xs = [p[0] for p in pts]
    fig, axes, top = frame("Under the calibrated reward, Gemma learned to answer \"not found\"",
                           "Gemma Stage 2b run, checked every 10 steps on 64 answerable validation questions (6 turns).\n"
                           "Step 0 is the distilled model the run started from.",
                           "data/runs/stage2b_v3/metrics_steps_0_80.jsonl", size=(9, 4.6), grid=(1, 2))
    for ax, ys, color, name, fmt, ylim in [
            (axes[0, 0], [p[1] for p in pts], ORANGE, "Answers \"not found\" when there is an answer",
             "{:.0f}%", (0, 50)),
            (axes[0, 1], [p[2] for p in pts], GRAY, "File F1", "{:.2f}", (0, 0.4))]:
        ax.plot(xs, ys, color=color, lw=2.2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)
        for i in (0, 1, len(xs) - 1):
            # Above the point, except where the line leaves it upward: the step-0 "not found" rate (label to the
            # right) and the F1 dip at step 10 (label below).
            off, ha, va = (0, 9), "center", "bottom"
            if i == 0 and color == ORANGE:
                off, ha, va = (9, -2), "left", "center"
            elif i == 1 and color == GRAY:
                off, ha, va = (0, -10), "center", "top"
            ax.annotate(fmt.format(ys[i]), (xs[i], ys[i]), xytext=off, textcoords="offset points", ha=ha, va=va,
                        color=TEXT, fontsize=11)
        ax.set_title(name, loc="left", color=TEXT, fontsize=12)
        ax.set_ylim(*ylim)
        ax.set_xticks(xs)
        if fmt.endswith("%"):
            ax.set_yticks(range(0, 51, 10), [f"{t}%" for t in range(0, 51, 10)])
        ax.set_xlabel("Training step", color=MUTED)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
    save(fig, top, "stage2b_timidity.png")


def gemma_signal() -> None:
    path = ROOT / "data/runs/stage3_gemma4_pilot/behavior_summary.jsonl"
    if not path.exists():
        print("skip gemma_signal.png (no data/runs/stage3_gemma4_pilot)")
        return
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    xs = [r["step"] for r in rows]
    fig, ax, top = frame("In Gemma's last run, about four in five answers scored zero",
                         "Gemma-4-E4B, Stage 3 recipe with the strict reward (stage3_simple), 16 questions x 8 attempts "
                         "per step.\nDots are single steps, and lines are 5-step averages.",
                         "data/runs/stage3_gemma4_pilot/behavior_summary.jsonl", size=(9, 4.8))
    series = [([100 * (1 - r["ans_r_pos"]) for r in rows], ORANGE, "Answers that scored exactly 0"),
              ([100 * r["zero_var_groups"] for r in rows], GRAY, "Questions where all 8 attempts scored the same")]
    for ys, color, label in series:
        sm = smooth(xs, ys)
        ax.scatter(xs, ys, s=12, color=color, alpha=0.35, linewidth=0)
        ax.plot(xs, sm, color=color, lw=2.2)
        last = max(i for i, v in enumerate(sm) if not math.isnan(v))
        ax.text(xs[last] + 0.8, sm[last], f"{label}\n(mean {sum(ys) / len(ys):.0f}%)", va="center", color=TEXT,
                fontsize=11)
    ax.set_xlim(0, 72)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xticks([1, 10, 20, 30, 40, 50])
    ax.set_xlabel("Training step", color=MUTED)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    save(fig, top, "gemma_signal.png")


def partial_credit() -> None:
    from mle_grep_env.replay import replay_eval_file
    from mle_grep_env.reward import RewardConfig

    if (paths := audit_paths()) is None or not (k2 := ROOT / "data/eval/k2_base_pi_full_test_t15.jsonl").exists():
        print("skip partial_credit.png (no data/eval transcripts)")
        return
    labels = [m for m, _ in AUDIT_MODELS]
    labels.insert(3, "K2-Horizon-3.7B, untrained")
    paths.insert(3, k2)

    def share(p: Path, cfg: RewardConfig) -> float:
        sc = replay_eval_file(p, cfg)
        return 100 * sum(s > 0 for s in sc) / len(sc)

    rows = [(lab, share(p, RewardConfig.stage3_simple()), share(p, RewardConfig.stage3_dense()))
            for lab, p in zip(labels, paths, strict=True)]
    dumbbell(rows, "partial_credit.png", "Partial credit gives the Gemma models 11-16 points more to learn from",
             "Share of the 2,530 test episodes that earn any reward: strict reward (stage3_simple) and with half\n"
             "credit for reading answer code (stage3_dense, the training reward). The strongest models gain 3-4.",
             "data/eval/*_pi_full_test*.jsonl rescored with both presets (src/mle_grep_env/replay.py)",
             xlabel="Episodes with a reward above 0 (%)", fmt="{:+.1f} pp", ends=("strict", "partial credit"),
             xmax=103, dodge=False)


def reward_example() -> None:
    """The step-90 episode of the worked example (REPORT §9.2), split into the three parts of the reward."""
    ep = next(r for r in load("k2_step90", "paired_24x7")["results"]
              if r["task_id"] == "LMCache__LMCache-5803" and r["harness_profile"] == "pi")
    rw = ep["reward"]
    p, r = rw["file_precision"], rw["file_recall"]
    f2 = 5 * p * r / (4 * p + r)
    read = 0.5 * rw["gt_spans_read_submitted_ratio"] + 0.5 * rw["gt_spans_read_ratio"]
    parts = [("File score (F2)", f2, "named 1 of the 2 answer files and no wrong ones"),
             ("Line score (F1)", rw["f1_line"],
              f"{rw['line_precision']:.0%} of its lines are answer lines, and they cover {rw['line_recall']:.0%} "
              "of the answer"),
             ("Read score", read, "read 7 of 8 answer spans, submitted 3:  (3/8 + 7/8) / 2")]
    total = sum(v for _, v, _ in parts) / 3
    assert abs(total - rw["total_reward"]) < 1e-6, (total, rw["total_reward"])
    fig, ax, top = frame(f"One answer, scored: the reward is the mean of three parts ({total:.2f})",
                         "Trained model (step 90) on the LMCache question of the worked example, pi format.",
                         "results/k2_step90/paired_24x7.json, task LMCache__LMCache-5803, src/mle_grep_env/reward.py",
                         size=(9, 3.9))
    for y, (_, v, why) in enumerate(parts):
        ax.barh(y, 1.0, color="#f3f3f3", height=0.6)
        ax.barh(y, v, color=BLUE, height=0.6)
        ax.text(v + 0.015, y, f"{v:.3f}", va="center", color=TEXT, fontsize=12, fontweight="bold")
        ax.text(1.03, y, why, va="center", color=MUTED, fontsize=10.5)
    ax.axvline(total, color=TEXT, lw=1.2, ls=(0, (3, 2)))
    ax.annotate(f"reward = mean of the three = {total:.2f}", (total, -0.55), xytext=(6, 0), textcoords="offset points",
                ha="left", va="bottom", color=TEXT, fontsize=11)  # beside the dashed line, not across it
    ax.set_yticks(range(len(parts)), [n for n, _, _ in parts], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 2.15)
    ax.set_ylim(2.5, -0.85)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    save(fig, top, "reward_example.png")


# ---------------------------------------------------------------- diagrams


def flow_diagram(name: str, size: tuple[float, float], boxes: dict[str, tuple[float, float, str, str, str]],
                 arrows: list[tuple[str, str, str, str]], width: float = 2.3, height: float = 1.0) -> None:
    """A box-and-arrow diagram in inches. boxes: key -> (x, y, title, detail, kind), with kind "input", "step" or
    "model". arrows: (from, to, label, kind), with kind "feed" (gray) or "loop" (blue). Arrows join the facing edges
    of two boxes in the same row or column. Saved as SVG with the text drawn as outlines, so it looks the same
    without the font installed."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fill = {"input": "#f4f4f4", "step": "white", "model": BLUE}
    edge = {"input": LIGHT, "step": BLUE, "model": BLUE}
    fig = plt.figure(figsize=size)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, size[0])
    ax.set_ylim(0, size[1])
    ax.axis("off")
    for x, y, title, detail, kind in boxes.values():
        ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height, linewidth=1.6,
                                    boxstyle="round,pad=0,rounding_size=0.14", facecolor=fill[kind],
                                    edgecolor=edge[kind]))
        ink = "white" if kind == "model" else TEXT
        ax.text(x, y + 0.17, title, ha="center", va="center", fontsize=12.5, fontweight="bold", color=ink)
        ax.text(x, y - 0.2, detail, ha="center", va="center", fontsize=10.5, linespacing=1.25,
                color="white" if kind == "model" else MUTED)
    for a, b, label, kind in arrows:
        (xa, ya, *_), (xb, yb, *_) = boxes[a], boxes[b]
        if ya == yb:  # same row
            sign = 1 if xb > xa else -1
            start, end = (xa + sign * width / 2, ya), (xb - sign * width / 2, yb)
            text_at, align = ((xa + xb) / 2, ya + 0.16), ("center", "bottom")
        else:  # same column
            sign = 1 if yb > ya else -1
            start, end = (xa, ya + sign * height / 2), (xb, yb - sign * height / 2)
            text_at, align = (xa + 0.14, (ya + yb) / 2), ("left", "center")
        color = BLUE if kind == "loop" else GRAY
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16, linewidth=2, color=color,
                                     shrinkA=3, shrinkB=3))
        if label:
            ax.text(*text_at, label, ha=align[0], va=align[1], fontsize=10.5, color=TEXT, linespacing=1.25)
    with plt.rc_context({"svg.fonttype": "path"}):
        fig.savefig(OUT / name, facecolor="white", metadata={"Date": None})
    plt.close(fig)
    print((OUT / name).relative_to(ROOT))


def how_it_works() -> None:
    """README: the practice exam. A pull request becomes a question with an answer key; the model searches, answers,
    is graded, and learns from its graded tries. Turn budgets are build_rl_dataset.py --turn-budgets (8, 10, 12)."""
    x = [1.35, 4.05, 6.75, 9.45]
    flow_diagram("how_it_works.svg", (10.8, 3.5), {
        "pr": (x[0], 2.65, "Merged pull request", "from 36 training\nrepositories", "input"),
        "q": (x[1], 2.65, "Question", "answer key: the code\nthe PR changed", "input"),
        "s": (x[2], 2.65, "Search a sandbox", "grep, glob, ls, read,\n8-12 turns", "step"),
        "a": (x[3], 2.65, "Answer", "files and lines,\nor \u201cnot found\u201d", "step"),
        "g": (x[3], 0.75, "Grade", "8 tries per question,\neach against the key", "step"),
        "m": (x[2], 0.75, "Model + LoRA", "the small add-on learns\nfrom the better tries", "model"),
    }, [("pr", "q", "", "feed"), ("q", "s", "", "feed"), ("s", "a", "", "loop"), ("a", "g", "", "loop"),
        ("g", "m", "", "loop"), ("m", "s", "", "loop")])


def training_loop() -> None:
    """REPORT §6: one training step (configs/train/k2_horizon_3p7b_lora64.yaml: train_batch_size 16, rollout.n 8,
    filter_groups on reward; turn budgets 8, 10, 12 from build_rl_dataset.py)."""
    x = [1.35, 4.05, 6.75]
    flow_diagram("training_loop.svg", (8.1, 3.5), {
        "d": (x[0], 2.65, "16 questions", "drawn by the\ncurriculum", "input"),
        "r": (x[1], 2.65, "8 tries each", "SGLang, 7 agent\nformats", "step"),
        "e": (x[2], 2.65, "Episodes", "read-only checkouts,\n8-12 turns", "step"),
        "w": (x[2], 0.75, "Reward", "per episode\n(stage3_dense)", "step"),
        "f": (x[1], 0.75, "Drop ties", "groups whose 8 rewards\nare all equal", "step"),
        "u": (x[0], 0.75, "Update the LoRA", "GRPO: each try against\nits group's average", "model"),
    }, [("d", "r", "", "loop"), ("r", "e", "", "loop"), ("e", "w", "", "loop"), ("w", "f", "", "loop"),
        ("f", "u", "", "loop"), ("u", "d", "next step", "loop")])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    per_repo()
    endings()
    capability()
    example_timeline()
    per_language()
    per_style()
    per_harness()
    gain_spread()
    metrics_overview()
    finish_by_turn()
    per_answer_files()
    funnel()
    curriculum()
    training_curve()
    training_behavior()
    k2_collapse()
    k2_temperature()
    model_switch()
    reward_ranking()
    stage2b_timidity()
    gemma_signal()
    partial_credit()
    reward_example()
    frontier()
    how_it_works()
    training_loop()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""CPU-only behavior analyzer for veRL Stage 3 `rollout_data_dir` & `validation_data_dir` JSONL dumps.

Reads `<step>.jsonl` (veRL `rollout_data_dir`) or `step_<step>.jsonl` (`validation_data_dir`),
computes answerable vs. unanswerable curves, per-harness health across all 7 profiles, and
anti-hacking / collapse alarms (`one_call_quit`, `one_turn_quit`, over-limit submissions,
timeouts, malformed tool calls).

Usage:
  # One-shot summary of all logged steps:
  python scripts/tools/analyze_rollouts.py --dir checkpoints/k2-horizon-3p7b-lora64-stage3/rollout_generations

  # Watch a running job (CPU only; writes behavior_summary.jsonl + behavior_report.md next to the rollouts):
  python scripts/tools/analyze_rollouts.py --dir checkpoints/k2-horizon-3p7b-lora64-stage3/rollout_generations --watch
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # run without installing
from mle_grep_env.utils import load_jsonl

_STEP_FILE_RE = re.compile(r"^(?:step_)?(\d+)\.jsonl$")
_MAX_FILES_MARKER = "exceeds max 6 unique files"
_WORD_SALAD_RE = re.compile(r"(?:\b[a-z]{3,}\b ){25,}")
_NON_ASST_BLOCK_RE = re.compile(r"<\|ifm\|im_start\|>(?:tool|user).*?(?:<\|ifm\|im_end\|>|$)", re.DOTALL)
_FOREIGN_SCRIPT_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\u0400-\u04ff\u0600-\u06ff\u0e00-\u0e7f\uac00-\ud7af]")


def _parse_step_num(path: Path) -> int | None:
    m = _STEP_FILE_RE.match(path.name)
    return int(m.group(1)) if m else None


def _discover_step_files(directory: Path) -> list[tuple[int, Path]]:
    if not directory.exists():
        return []
    found: list[tuple[int, Path]] = []
    for p in directory.iterdir():
        if p.is_file() and (st := _parse_step_num(p)) is not None:
            found.append((st, p))
    found.sort(key=lambda x: x[0])
    return found


def _mean(vals: list[float]) -> float:
    return (sum(vals) / len(vals)) if vals else 0.0


def _parse_gts(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            obj = json.loads(raw)
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _f(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    v = row.get(key)
    if v is None:
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def analyze_step_rows(step: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute structured behavior metrics, per-harness health, and alarms for one step's episodes."""
    n = len(rows)
    if n == 0:
        return {"step": step, "n": 0, "alarms": ["EMPTY_STEP"]}

    ans_rows: list[dict[str, Any]] = []
    unans_rows: list[dict[str, Any]] = []
    by_harness: dict[str, list[dict[str, Any]]] = defaultdict(list)

    max_files_eps = 0
    word_salad_eps = 0
    out_chars: list[float] = []

    enriched_all: list[dict[str, Any]] = []
    for r in rows:
        gts = _parse_gts(r.get("gts"))
        if "submitted" not in r:
            raise ValueError("Rollout row lacks reward_extra_info columns (e.g. `submitted`); dump it with verl's rollout_data_dir.")
        is_unans = bool(_f(r, "is_unanswerable", 1.0 if not gts.get("gt_files", True) else 0.0) >= 0.5)
        harness = str(gts.get("harness_profile") or r.get("harness_profile") or "unknown")
        out_text = str(r.get("output") or "")
        out_chars.append(float(len(out_text)))
        mf_hit = _MAX_FILES_MARKER in out_text
        asst_only = _NON_ASST_BLOCK_RE.sub("", out_text)
        ws_hit = bool(_WORD_SALAD_RE.search(asst_only)) or (len(_FOREIGN_SCRIPT_RE.findall(asst_only)) >= 3)
        if mf_hit:
            max_files_eps += 1
        if ws_hit:
            word_salad_eps += 1

        enriched = {**r, "_harness": harness, "_mf_hit": mf_hit, "_is_unans": is_unans}
        enriched_all.append(enriched)
        by_harness[harness].append(enriched)
        if is_unans:
            unans_rows.append(enriched)
        else:
            ans_rows.append(enriched)

    def _rew(r: dict[str, Any]) -> float:
        return _f(r, "score", _f(r, "reward", 0.0))

    submitted_rate = _mean([_f(r, "submitted", 0.0) for r in enriched_all])
    timeout_rate = 1.0 - submitted_rate
    malformed_mean = _mean([_f(r, "malformed_calls", 0.0) for r in enriched_all])
    dup_mean = _mean([_f(r, "duplicate_calls", 0.0) for r in enriched_all])
    max_files_rate = max_files_eps / n
    word_salad_rate = word_salad_eps / n
    nonempty_sub_rows = [r for r in enriched_all if _f(r, "has_nonempty_submit", 0.0) > 0.5]
    unread_line_share = _mean([_f(r, "unread_line_share", 0.0) for r in nonempty_sub_rows])
    by_prompt: dict[str, list[float]] = defaultdict(list)
    for r in enriched_all:
        # veRL assigns unique per-rollout uids, so group G=8 rollouts by exact prompt text
        pkey = str(r.get("input") or r.get("uid") or "")
        by_prompt[pkey].append(_rew(r))
    zero_var_groups = (
        sum(1 for scs in by_prompt.values() if len(scs) >= 2 and (max(scs) - min(scs)) < 1e-6) / len(by_prompt)
        if by_prompt
        else 0.0
    )
    one_call_quit_rate = _mean([_f(r, "one_call_quit", 0.0) for r in enriched_all])
    one_turn_quit_rate = _mean([_f(r, "one_turn_quit", 0.0) for r in enriched_all])
    zero_call_quit_rate = _mean([_f(r, "zero_call_quit", 0.0) for r in enriched_all])

    ans_r_pos = _mean([1.0 if _rew(r) > 0.0 else 0.0 for r in ans_rows])
    ans_abstain = _mean([_f(r, "abstained", 0.0) for r in ans_rows])
    unans_valid = _mean([1.0 if _rew(r) > 0.0 else 0.0 for r in unans_rows])
    unans_abstain = _mean([_f(r, "abstained", 0.0) for r in unans_rows])

    ans_by_prompt: dict[str, list[float]] = defaultdict(list)
    for r in ans_rows:
        ans_by_prompt[str(r.get("input") or r.get("uid") or "")].append(_rew(r))
    ans_best_of_k = _mean([max(scs) for scs in ans_by_prompt.values()]) if ans_by_prompt else 0.0
    ans_pass_at_k = _mean([1.0 if max(scs) > 0.0 else 0.0 for scs in ans_by_prompt.values()]) if ans_by_prompt else 0.0

    harness_summary: dict[str, dict[str, Any]] = {}
    for h, h_rows in sorted(by_harness.items()):
        harness_summary[h] = {
            "n": len(h_rows),
            "reward": round(_mean([_rew(r) for r in h_rows]), 4),
            "submitted": round(_mean([_f(r, "submitted", 0.0) for r in h_rows]), 3),
            "malformed": round(_mean([_f(r, "malformed_calls", 0.0) for r in h_rows]), 3),
            "calls_per_turn": round(_mean([_f(r, "calls_per_turn", 0.0) for r in h_rows]), 2),
        }

    alarms: list[str] = []
    if timeout_rate > 0.15:
        alarms.append(f"HIGH_TIMEOUT({100 * timeout_rate:.1f}%)")
    if ans_rows and ans_abstain > 0.25:
        alarms.append(f"HIGH_ANS_ABSTAIN({100 * ans_abstain:.1f}%)")
    if one_turn_quit_rate > 0.15:
        alarms.append(f"HIGH_ONE_TURN_QUIT({100 * one_turn_quit_rate:.1f}%)")
    if malformed_mean > 0.50:
        alarms.append(f"HIGH_MALFORMED({malformed_mean:.2f}/ep)")
    if word_salad_rate >= 0.03:
        alarms.append(f"HIGH_WORD_SALAD({100 * word_salad_rate:.1f}%)")
    if len(ans_rows) >= 8 and ans_r_pos == 0.0:
        alarms.append("ALL_ZERO_ANS_REWARD")
    for h, hs in harness_summary.items():
        if hs["n"] >= 4 and (hs["submitted"] < 0.50 or hs["malformed"] > 1.0):
            alarms.append(f"HARNESS_DEGRADED:{h}(sub={hs['submitted']:.2f},mal={hs['malformed']:.2f})")

    return {
        "step": step,
        "n": n,
        "n_ans": len(ans_rows),
        "n_unans": len(unans_rows),
        "reward": round(_mean([_rew(r) for r in enriched_all]), 4),
        "ans_reward": round(_mean([_rew(r) for r in ans_rows]), 4),
        "ans_r_pos": round(ans_r_pos, 4),
        "ans_best_of_k": round(ans_best_of_k, 4),
        "ans_pass_at_k": round(ans_pass_at_k, 4),
        "ans_span_score": round(_mean([_f(r, "span_score", 0.0) for r in ans_rows]), 4),
        "ans_f1_file": round(_mean([_f(r, "f1_file", 0.0) for r in ans_rows]), 4),
        "ans_file_recall": round(_mean([_f(r, "file_recall", 0.0) for r in ans_rows]), 4),
        "ans_f1_line": round(_mean([_f(r, "f1_line", 0.0) for r in ans_rows]), 4),
        "ans_gt_read_sub": round(
            _mean([_f(r, "gt_spans_read_submitted", _f(r, "gt_spans_read", 0.0)) for r in ans_rows]), 4
        ),
        "ans_abstain": round(ans_abstain, 4),
        "unans_reward": round(_mean([_rew(r) for r in unans_rows]), 4),
        "unans_valid": round(unans_valid, 4),
        "unans_abstain": round(unans_abstain, 4),
        "submitted": round(submitted_rate, 4),
        "timeout_rate": round(timeout_rate, 4),
        "turns_used": round(_mean([_f(r, "turns_used", 0.0) for r in enriched_all]), 2),
        "calls_per_turn": round(_mean([_f(r, "calls_per_turn", 0.0) for r in enriched_all]), 2),
        "explore_calls": round(_mean([_f(r, "effective_explore_calls", 0.0) for r in enriched_all]), 2),
        "read_calls": round(_mean([_f(r, "effective_read_calls", 0.0) for r in enriched_all]), 2),
        "malformed_calls": round(malformed_mean, 3),
        "duplicate_calls": round(dup_mean, 3),
        "unread_line_share": round(unread_line_share, 4),
        "zero_var_groups": round(zero_var_groups, 4),
        "max_files_rate": round(max_files_rate, 4),
        "word_salad_rate": round(word_salad_rate, 4),
        "one_call_quit": round(one_call_quit_rate, 4),
        "one_turn_quit": round(one_turn_quit_rate, 4),
        "zero_call_quit": round(zero_call_quit_rate, 4),
        "avg_output_chars": round(_mean(out_chars), 1),
        "by_harness": harness_summary,
        "alarms": alarms,
    }


def _format_step_line(s: dict[str, Any]) -> str:
    alarm_str = f"  ALARMS={','.join(s['alarms'])}" if s.get("alarms") else ""
    return (
        f"step={s['step']:>3} (n={s['n']:>3} | {s['n_ans']}a/{s['n_unans']}u) "
        f"rew={s['reward']:.4f} | ans: R={s['ans_reward']:.4f} R>0={100*s['ans_r_pos']:4.1f}% "
        f"f1f={s['ans_f1_file']:.3f} Rf={s['ans_file_recall']:.3f} f1l={s['ans_f1_line']:.3f} "
        f"gtr={s['ans_gt_read_sub']:.3f} abs={100*s['ans_abstain']:4.1f}% | "
        f"unans: val={100*s['unans_valid']:4.1f}% abs={100*s['unans_abstain']:4.1f}% | "
        f"c/t={s['calls_per_turn']:.2f} t={s['turns_used']:.1f} to={100*s['timeout_rate']:4.1f}% "
        f"mal={s['malformed_calls']:.2f} 1tq={100*s['one_turn_quit']:4.1f}%"
        f"{alarm_str}"
    )


def _render_markdown_report(summaries: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage 3 Live Rollout Behavior Report",
        "",
        "| Step | `n` (a/u) | Ans `R` | Ans `R>0` | `f1_file` | `R_file` | `f1_line` | `GT_read` | Ans Abs | Unans Valid | `c/t` | Turns | Timeout | Mal | `1t_quit` | Alarms |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in summaries:
        alarms = ", ".join(s.get("alarms") or []) or "—"
        lines.append(
            f"| {s['step']} | {s['n_ans']}/{s['n_unans']} | {s['ans_reward']:.4f} | {100*s['ans_r_pos']:.1f}% | "
            f"{s['ans_f1_file']:.3f} | {s['ans_file_recall']:.3f} | {s['ans_f1_line']:.3f} | {s['ans_gt_read_sub']:.3f} | "
            f"{100*s['ans_abstain']:.1f}% | {100*s['unans_valid']:.1f}% | {s['calls_per_turn']:.2f} | {s['turns_used']:.1f} | "
            f"{100*s['timeout_rate']:.1f}% | {s['malformed_calls']:.2f} | "
            f"{100*s['one_turn_quit']:.1f}% | {alarms} |"
        )

    if summaries:
        agg_h: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for s in summaries[-10:]:
            for h, hs in (s.get("by_harness") or {}).items():
                cnt = float(hs["n"])
                agg_h[h]["n"] += cnt
                for k in ("reward", "submitted", "malformed", "calls_per_turn"):
                    agg_h[h][k] += float(hs[k]) * cnt
        lines.extend(
            [
                "",
                f"## Per-Harness Health (Last {min(10, len(summaries))} Steps)",
                "",
                "| Harness | Episodes | Reward | Submit% | Malformed/ep | Calls/Turn |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for h in sorted(agg_h):
            cnt = max(1.0, agg_h[h]["n"])
            lines.append(
                f"| `{h}` | {int(agg_h[h]['n'])} | {agg_h[h]['reward']/cnt:.4f} | "
                f"{100*agg_h[h]['submitted']/cnt:.1f}% | {agg_h[h]['malformed']/cnt:.2f} | "
                f"{agg_h[h]['calls_per_turn']/cnt:.2f} |"
            )
    return "\n".join(lines) + "\n"


def _wait_stable(path: Path, settle_s: float = 2.0) -> None:
    prev = -1
    since = time.monotonic()
    while True:
        size = path.stat().st_size if path.exists() else 0
        if size > 0 and size == prev:
            if time.monotonic() - since >= settle_s:
                return
        else:
            prev = size
            since = time.monotonic()
        time.sleep(0.5)


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze veRL Stage 3 rollout JSONLs (one-shot or background --watch).")
    p.add_argument("--dir", type=Path, required=True, help="Directory containing `<step>.jsonl` or `step_<step>.jsonl`")
    p.add_argument("--summary-jsonl", type=Path, default=None, help="Output JSONL path (default: <dir>/behavior_summary.jsonl)")
    p.add_argument("--report-md", type=Path, default=None, help="Output Markdown report (default: <dir>/behavior_report.md)")
    p.add_argument("--watch", action="store_true", help="Continuously watch --dir for new steps")
    p.add_argument("--poll-seconds", type=float, default=15.0)
    p.add_argument("--tail", type=int, default=0, help="Show only the last N steps in one-shot mode (0 = all)")
    p.add_argument("--show-failures", type=int, default=0, help="Print K lowest-reward episodes from latest step")
    args = p.parse_args()

    summary_path = args.summary_jsonl or (args.dir / "behavior_summary.jsonl")
    report_path = args.report_md or (args.dir / "behavior_report.md")

    seen_steps: dict[int, dict[str, Any]] = {}
    if args.watch and summary_path.exists():
        for rec in load_jsonl(summary_path):
            if "step" in rec:
                seen_steps[int(rec["step"])] = rec

    def _process_once() -> list[dict[str, Any]]:
        step_files = _discover_step_files(args.dir)
        new_recs: list[dict[str, Any]] = []
        for st, fp in step_files:
            if st in seen_steps:
                continue
            if args.watch:
                _wait_stable(fp)
            rows = load_jsonl(fp)
            rec = analyze_step_rows(st, rows)
            seen_steps[st] = rec
            new_recs.append(rec)
            print(_format_step_line(rec), flush=True)

        if new_recs or (not args.watch and seen_steps):
            ordered = [seen_steps[k] for k in sorted(seen_steps)]
            if args.dir.exists():
                summary_path.parent.mkdir(parents=True, exist_ok=True)
                with summary_path.open("w", encoding="utf-8") as fh:
                    for rec in ordered:
                        fh.write(json.dumps(rec) + "\n")
                report_path.write_text(_render_markdown_report(ordered), encoding="utf-8")
        return new_recs

    if args.watch:
        print(f"[watch] Monitoring {args.dir} every {args.poll_seconds:.0f}s (report -> {report_path})", flush=True)
        while True:
            try:
                _process_once()
            except Exception as exc:
                print(f"[watch] Warning: {exc}", flush=True)
            time.sleep(args.poll_seconds)
    else:
        step_files = _discover_step_files(args.dir)
        if args.tail > 0:
            step_files = step_files[-args.tail :]
        if not step_files:
            print(f"No `<step>.jsonl` files found in {args.dir}")
            return
        for st, fp in step_files:
            rows = load_jsonl(fp)
            rec = analyze_step_rows(st, rows)
            seen_steps[st] = rec
            print(_format_step_line(rec))
        ordered = [seen_steps[k] for k in sorted(seen_steps)]
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w", encoding="utf-8") as fh:
            for rec in ordered:
                fh.write(json.dumps(rec) + "\n")
        report_path.write_text(_render_markdown_report(ordered), encoding="utf-8")
        print(f"\nSaved {len(ordered)} step summaries -> {summary_path} & {report_path}")

        if args.show_failures > 0:
            last_st, last_fp = step_files[-1]
            rows = load_jsonl(last_fp)
            rows.sort(key=lambda r: _f(r, "score", _f(r, "reward", 0.0)))
            print(f"\n=== Lowest {min(args.show_failures, len(rows))} episodes from step {last_st} ===")
            for i, r in enumerate(rows[: args.show_failures], 1):
                gts = _parse_gts(r.get("gts"))
                rec = r
                out_tail = str(r.get("output") or "")[-600:].replace("\n", "\\n")
                print(
                    f"[{i}] score={_f(r, 'score', _f(r, 'reward')):.3f} repo={gts.get('repo')} "
                    f"harness={gts.get('harness_profile')} unans={_f(rec, 'is_unanswerable'):.0f} "
                    f"sub={_f(rec, 'submitted'):.0f} mal={_f(rec, 'malformed_calls'):.0f} turns={_f(rec, 'turns_used'):.0f}\n"
                    f"    tail: {out_tail}"
                )


if __name__ == "__main__":
    main()

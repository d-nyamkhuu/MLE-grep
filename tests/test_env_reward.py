"""Localization metrics shared by every reward preset: file / span-hit / line F1 and neutral files."""

import pytest

from mle_grep_env.reward import RewardConfig, compute_reward

METRICS = RewardConfig.teacher_mode()  # no read clipping, total = span_score


def _score(pred, gt_spans, neutral=()):
    gt_files = sorted({s["file"] for s in gt_spans})
    return compute_reward(predicted_spans=pred, gt_files=gt_files, gt_spans=gt_spans, neutral_files=neutral, cfg=METRICS)


def test_perfect_submission_and_neutral_file_exemption():
    gt = [{"file": "vllm/engine/llm_engine.py", "start": 100, "end": 120}]
    neutral = ["vllm/core/scheduler.py"]

    exact = _score(gt, gt, neutral)
    assert exact.f1_file == 1.0 and exact.f1_line == 1.0 and exact.total_reward == pytest.approx(1.0)

    # Submitting a neutral file costs no precision.
    r = _score(gt + [{"file": "vllm/core/scheduler.py", "start": 10, "end": 50}], gt, neutral)
    assert r.file_precision == 1.0 and r.line_precision == 1.0 and r.total_reward == pytest.approx(1.0)

    # An unrelated file does.
    r = _score(gt + [{"file": "vllm/random_other.py", "start": 10, "end": 50}], gt, neutral)
    assert r.file_precision == 0.5 and r.fp_files == 1 and r.total_reward < 0.75


def test_span_hit_surgical_and_enclosure_vs_whole_file_dump():
    # A surgical span inside a large GT function is a hit.
    r = _score([{"file": "pkg/a.py", "start": 40, "end": 55}], [{"file": "pkg/a.py", "start": 10, "end": 110}])
    assert r.f1_file == 1.0 and r.f1_span_hit == 1.0 and r.span_score > 0.7

    # A function-sized span enclosing a small GT edit is a hit.
    assert _score([{"file": "pkg/a.py", "start": 1, "end": 40}], [{"file": "pkg/a.py", "start": 10, "end": 17}]).f1_span_hit == pytest.approx(1.0)
    assert _score([{"file": "pkg/a.py", "start": 35, "end": 59}], [{"file": "pkg/a.py", "start": 47, "end": 47}]).f1_span_hit == pytest.approx(1.0)

    # A whole-file dump around the same edit is not.
    assert _score([{"file": "pkg/a.py", "start": 1, "end": 200}], [{"file": "pkg/a.py", "start": 10, "end": 17}]).f1_span_hit == 0.0

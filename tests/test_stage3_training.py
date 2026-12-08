"""Unit tests for the Stage 3 dense reward, curriculum sampling and DAPO trainer helpers."""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from mle_grep_env.integrations.dapo_curriculum import (
    CurriculumBatchSampler,
    CurriculumIndexSampler,
    parse_curriculum_phases,
)
from mle_grep_env.integrations.verl_dapo_trainer import (
    compute_initial_dispatch_count,
    compute_smart_refill_count,
)
from mle_grep_env.replay import parse_episode_record, score_episode
from mle_grep_env.reward import RewardConfig, compute_reward
from mle_grep_env.tools import ReadSpan
from scripts.tools.analyze_rollouts import analyze_step_rows

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_CONFIG = yaml.safe_load((REPO_ROOT / "configs/train/k2_horizon_3p7b_lora64.yaml").read_text())
LUNA_PHASES = parse_curriculum_phases(TRAIN_CONFIG["trainer"]["v1"]["sampler"]["sampler_kwargs"]["curriculum"]["phases"])


def _check_dense_parity(predicted_spans, gt_files, gt_spans, read_spans=(), did_submit=True):
    cfg = RewardConfig.stage3_dense()
    bd = compute_reward(
        predicted_spans=predicted_spans,
        gt_files=gt_files,
        gt_spans=gt_spans,
        read_spans=read_spans,
        did_submit=did_submit,
        explore_calls=4,
        read_calls=len(read_spans),
        cfg=cfg,
    )
    row = {
        "task_id": "dense_test",
        "gt_files": list(gt_files),
        "submitted_spans": list(predicted_spans),
        "info": {"reason": "submitted" if did_submit else "max_turns", "explore_calls": 4, "read_calls": len(read_spans)},
        "reward": bd.to_dict(),
    }
    replayed = score_episode(parse_episode_record(row), cfg)
    assert math.isclose(bd.total_reward, replayed, abs_tol=1e-12), f"{bd.total_reward} != {replayed}"
    return bd


def test_stage3_dense_partial_credit_and_anti_hacking(monkeypatch):
    monkeypatch.setenv("MLE_GREP_REWARD_PRESET", "stage3_dense")
    assert RewardConfig.from_env() == RewardConfig.stage3_dense()

    gt_files = ["pkg/engine.py"]
    gt_spans = [{"file": "pkg/engine.py", "start": 95, "end": 100}]

    # 1. Exact surgical hit -> 1.0
    bd_exact = _check_dense_parity(
        predicted_spans=[{"file": "pkg/engine.py", "start": 95, "end": 100}],
        gt_files=gt_files,
        gt_spans=gt_spans,
        read_spans=[ReadSpan("pkg/engine.py", 80, 120)],
    )
    assert math.isclose(bd_exact.total_reward, 1.0, abs_tol=1e-9)

    # 2. Found & read GT file (wrong region, didn't read GT span), submitted read lines in GT file -> F2_file/3 = 1/3
    bd_file_only = _check_dense_parity(
        predicted_spans=[{"file": "pkg/engine.py", "start": 10, "end": 20}],
        gt_files=gt_files,
        gt_spans=gt_spans,
        read_spans=[ReadSpan("pkg/engine.py", 1, 50)],
    )
    assert math.isclose(bd_file_only.total_reward, 1.0 / 3.0, abs_tol=1e-9)

    # 3. Found & read GT span, submitted wrong lines in GT file -> (1 + 0 + 0.5)/3 = 0.5
    bd_file_and_read = _check_dense_parity(
        predicted_spans=[{"file": "pkg/engine.py", "start": 10, "end": 20}],
        gt_files=gt_files,
        gt_spans=gt_spans,
        read_spans=[ReadSpan("pkg/engine.py", 1, 120)],
    )
    assert math.isclose(bd_file_and_read.total_reward, 0.5, abs_tol=1e-9)

    # 4. Read GT span, submitted completely wrong file -> (0 + 0 + 0.5)/3 = 1/6
    bd_read_only = _check_dense_parity(
        predicted_spans=[{"file": "pkg/other.py", "start": 1, "end": 10}],
        gt_files=gt_files,
        gt_spans=gt_spans,
        read_spans=[ReadSpan("pkg/engine.py", 80, 120), ReadSpan("pkg/other.py", 1, 20)],
    )
    assert math.isclose(bd_read_only.total_reward, 1.0 / 6.0, abs_tol=1e-9)

    # 5. Anti-hack: unread [1,1] spam on GT file -> 0.0 (read clipping)
    bd_unread_spam = _check_dense_parity(
        predicted_spans=[{"file": "pkg/engine.py", "start": 95, "end": 100}],
        gt_files=gt_files,
        gt_spans=gt_spans,
        read_spans=[],
    )
    assert bd_unread_spam.total_reward == 0.0

    # 6. Anti-hack: read GT span + abstain on answerable -> 0.0 (blocks read-and-quit!)
    bd_read_quit = _check_dense_parity(
        predicted_spans=[],
        gt_files=gt_files,
        gt_spans=gt_spans,
        read_spans=[ReadSpan("pkg/engine.py", 80, 120)],
    )
    assert bd_read_quit.total_reward == 0.0

    # 7. Timeout (no submit) even after reading GT span -> 0.0
    bd_timeout = _check_dense_parity(
        predicted_spans=[],
        gt_files=gt_files,
        gt_spans=gt_spans,
        read_spans=[ReadSpan("pkg/engine.py", 80, 120)],
        did_submit=False,
    )
    assert bd_timeout.total_reward == 0.0


def test_curriculum_batch_sampler_phases_shuffle_and_resume():
    tiers = ["easy"] * 100 + ["medium"] * 80 + ["hard"] * 40 + ["unans"] * 30
    sampler = CurriculumBatchSampler(tiers, batch_size=32, phases=LUNA_PHASES, shuffle=True, seed=123)

    # Phase 1 (step 1..25): strictly easy + unans
    sampler.set_step(1)
    b1 = sampler.sample_batch()
    assert len(b1) == 32
    c1 = Counter(tiers[i] for i in b1)
    assert c1["medium"] == 0 and c1["hard"] == 0
    assert c1["easy"] == 29 and c1["unans"] == 3
    # Shuffled (not monotonically sorted) and no duplicates before pool exhaustion
    assert b1 != sorted(b1)
    assert len(set(b1)) == 32

    # Save/restore state reproduces identical next batch
    snap = sampler.state_dict()
    b_next_orig = sampler.sample_batch()
    sampler2 = CurriculumBatchSampler(tiers, batch_size=32, phases=LUNA_PHASES, shuffle=True, seed=123)
    sampler2.load_state_dict(snap)
    assert sampler2.sample_batch() == b_next_orig

    # Phase 2 (step 26..60): 45% easy, 45% medium, 10% unans, 0% hard
    sampler.set_step(26)
    b2 = sampler.sample_batch()
    c2 = Counter(tiers[i] for i in b2)
    assert c2["hard"] == 0
    assert c2["easy"] >= 14 and c2["medium"] >= 14 and c2["unans"] >= 3

    # Phase 3 (step 61+): includes easy, medium, hard, unans
    sampler.set_step(61)
    b3 = sampler.sample_batch()
    c3 = Counter(tiers[i] for i in b3)
    assert c3["easy"] > 0 and c3["medium"] > 0 and c3["hard"] > 0 and c3["unans"] > 0


def test_curriculum_index_sampler_and_smart_dapo_refill_math():
    tiers = ["easy"] * 120 + ["medium"] * 90 + ["hard"] * 50 + ["unans"] * 40
    idx_sampler = CurriculumIndexSampler(
        tiers=tiers,
        chunk_size=32,
        phases=LUNA_PHASES,
        shuffle=True,
        seed=42,
    )
    idx_sampler.set_step(1)
    first_32 = [idx_sampler.next_index() for _ in range(32)]
    c1 = Counter(tiers[i] for i in first_32)
    assert c1["easy"] == 29 and c1["unans"] == 3 and c1["medium"] == 0 and c1["hard"] == 0

    # Pull 5 from phase 1, snapshot, verify bit-exact resume
    _ = [idx_sampler.next_index() for _ in range(5)]
    snap = idx_sampler.state_dict()
    next_10 = [idx_sampler.next_index() for _ in range(10)]
    idx_sampler2 = CurriculumIndexSampler(
        tiers=tiers,
        chunk_size=32,
        phases=LUNA_PHASES,
        shuffle=True,
        seed=42,
    )
    idx_sampler2.load_state_dict(snap)
    assert [idx_sampler2.next_index() for _ in range(10)] == next_10

    # Immediate phase transition flush at Step 26 (no stale Phase 1 buffered indices!)
    idx_sampler.set_step(26)
    p2_32 = [idx_sampler.next_index() for _ in range(32)]
    c2 = Counter(tiers[i] for i in p2_32)
    assert c2["hard"] == 0 and c2["medium"] >= 14 and c2["easy"] >= 14

    # Smart DAPO wave-1 dispatch & expected-deficit refill math
    assert compute_initial_dispatch_count(32, 0.72, max_inflight_prompts=64) == 45
    assert compute_initial_dispatch_count(32, 0.98, max_inflight_prompts=64) == 33
    assert compute_initial_dispatch_count(32, 0.25, max_inflight_prompts=64, overshoot_cap=1.65) == 53
    # No refill needed when inflight expected informative >= target
    assert compute_smart_refill_count(32, n_sampleable=20, n_inflight=20, ema_keep_rate=0.72, max_inflight_prompts=64) == 0
    # Refill fires when expected < target
    assert compute_smart_refill_count(32, n_sampleable=20, n_inflight=10, ema_keep_rate=0.72, max_inflight_prompts=64) == 7
    # Never stalls when inflight == 0 and sampleable < target
    assert compute_smart_refill_count(32, n_sampleable=30, n_inflight=0, ema_keep_rate=0.72, max_inflight_prompts=64) == 3
    assert compute_smart_refill_count(32, n_sampleable=32, n_inflight=0, ema_keep_rate=0.72, max_inflight_prompts=64) == 0


def test_configure_v1_bypass_mode_wiring_and_guards():
    import pytest

    from mle_grep_env.integrations.verl_dapo_trainer import configure_v1_bypass_mode

    def _base_cfg(**overrides):
        cfg = {
            "data": {"train_batch_size": 16},
            "algorithm": {
                "rollout_correction": {
                    "bypass_mode": True,
                    "loss_type": "reinforce",
                    "rollout_is": "token",
                    "rollout_is_threshold": 2.0,
                    "rollout_rs": "seq_mean_k3",
                    "rollout_rs_threshold": 0.03,
                }
            },
            "actor_rollout_ref": {
                "actor": {
                    "ppo_epochs": 1,
                    "ppo_mini_batch_size": 16,
                    "policy_loss": {"loss_mode": "vanilla"},
                },
                "rollout": {"calculate_log_probs": True},
            },
        }
        for k, v in overrides.items():
            parts = k.split(".")
            d = cfg
            for p in parts[:-1]:
                d = d[p]
            d[parts[-1]] = v
        return cfg

    # 1. Valid 1-epoch, 1-minibatch REINFORCE bypass wiring
    cfg = _base_cfg()
    assert configure_v1_bypass_mode(cfg) is True
    pl = cfg["actor_rollout_ref"]["actor"]["policy_loss"]
    assert pl["loss_mode"] == "bypass_mode"
    assert pl["rollout_correction"]["_target_"] == "verl.trainer.config.algorithm.RolloutCorrectionConfig"
    assert pl["rollout_correction"]["loss_type"] == "reinforce"
    assert pl["rollout_correction"]["rollout_is"] == "token"
    assert pl["rollout_correction"]["rollout_is_threshold"] == 2.0
    assert pl["rollout_correction"]["rollout_rs"] == "seq_mean_k3"
    assert pl["rollout_correction"]["rollout_rs_threshold"] == 0.03

    # 2. bypass_mode=False is a clean no-op
    cfg_off = _base_cfg(**{"algorithm.rollout_correction.bypass_mode": False})
    assert configure_v1_bypass_mode(cfg_off) is False
    assert cfg_off["actor_rollout_ref"]["actor"]["policy_loss"]["loss_mode"] == "vanilla"

    # 3. Guardrails reject unsafe multi-epoch / multi-minibatch / batch-norm / missing logprobs configs
    with pytest.raises(ValueError, match="ppo_epochs==1"):
        configure_v1_bypass_mode(_base_cfg(**{"actor_rollout_ref.actor.ppo_epochs": 2}))
    with pytest.raises(ValueError, match="1 mini-batch"):
        configure_v1_bypass_mode(_base_cfg(**{"actor_rollout_ref.actor.ppo_mini_batch_size": 8}))
    with pytest.raises(ValueError, match="calculate_log_probs=true"):
        configure_v1_bypass_mode(_base_cfg(**{"actor_rollout_ref.rollout.calculate_log_probs": False}))
    with pytest.raises(ValueError, match="rollout_is_batch_normalize"):
        configure_v1_bypass_mode(_base_cfg(**{"algorithm.rollout_correction.rollout_is_batch_normalize": True}))


def test_analyzer_summarizes_reward_extra_rows():
    row = {
        "input": "prompt",
        "output": "</ifm|think><ifm|tool_calls>...</ifm|tool_calls>",
        "score": 1.0,
        "gts": {"gt_files": ["pkg/engine.py"], "harness_profile": "pi"},
        "submitted": 1.0,
        "is_unanswerable": 0.0,
        "f1_file": 1.0,
        "f1_line": 1.0,
        "malformed_calls": 0.0,
        "turns_used": 2.0,
    }
    summary = analyze_step_rows(1, [row])
    assert summary["submitted"] == 1.0
    assert summary["ans_f1_file"] == 1.0

    with pytest.raises(ValueError, match="reward_extra_info"):
        analyze_step_rows(1, [{"output": "", "gts": {"gt_files": ["a.py"]}}])

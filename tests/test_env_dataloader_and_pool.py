"""Tests for Easy DataLoader Trick, GroupedBatchSampler, CheckoutPool, and multi-turn MLEgrepEnv."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from mle_grep_env.checkout_pool import CheckoutPool
from mle_grep_env.dataloader import DataLoaderConfig, GroupedBatchSampler, MLEgrepDataset
from mle_grep_env.env import MLEgrepEnv


def _git(args: list[str], cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True).stdout.strip()


def _make_bare_repo(tmp_path: Path) -> tuple[Path, str]:
    work = tmp_path / "work"
    work.mkdir()
    _git(["init"], work)
    _git(["config", "user.email", "t@example.com"], work)
    _git(["config", "user.name", "Test"], work)

    (work / "pkg").mkdir()
    (work / "pkg" / "helper.py").write_text("def clamp(x):\n    return max(0, x)\n", encoding="utf-8")
    (work / "pkg" / "engine.py").write_text(
        "from pkg.helper import clamp\n\n"
        "def run_step(n: int) -> int:\n"
        "    return clamp(n)\n",
        encoding="utf-8",
    )
    (work / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    _git(["add", "."], work)
    _git(["commit", "-m", "init"], work)
    oid = _git(["rev-parse", "HEAD"], work)

    repos_dir = tmp_path / "repos"
    repos_dir.mkdir()
    _git(["clone", "--bare", str(work), str(repos_dir / "org__demo.git")], tmp_path)
    return repos_dir, oid


def test_dataloader_epoch_rotation_easy_trick_and_grouping(tmp_path: Path):
    ds_path = tmp_path / "train.jsonl"
    rows = []
    for i in range(40):
        rows.append(
            {
                "task_id": f"org__demo-{i}",
                "repo": "org/demo" if i < 20 else "org/other",
                "base_commit": "aaa111" if i % 2 == 0 else "bbb222",
                "language": "python",
                "query_type": "real_pr",
                "changed_lines": 15,
                "paths_scrubbed": i % 5 != 0,
                "query": f"Original query with traceback {i}",
                "query_terse_ide": f"terse {i}",
                "query_noisy_casual": f"noisy {i}",
                "query_symptom_debug": f"debug {i}",
                "query_agent_handoff": f"handoff {i}",
                "query_feature_plan": f"plan {i}",
                "query_arch_how": f"how {i}",
                "gt_files": ["pkg/engine.py", "pkg/sched.py"],
                "gt_spans": [{"file": "pkg/engine.py", "start": 3, "end": 4, "symbol": "run_step"}],
                "neutral_files": ["pkg/helper.py"],
            }
        )
    ds_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    cfg = DataLoaderConfig(dir_hint_ratio=0.35, neutral_anchor_ratio=0.35, raw_traceback_ratio=0.25)
    ds = MLEgrepDataset(ds_path, cfg)

    # Same task rotates query style across epochs
    s_ep0 = ds.get_sample(0, epoch=0, style_override=None)
    s_ep1 = ds.get_sample(0, epoch=1, style_override=None)
    assert s_ep0.query_source_col != s_ep1.query_source_col

    # Easy DataLoader Trick produces dir hints and neutral anchors without leaking gt_files
    samples = [ds.get_sample(i, epoch=0) for i in range(len(ds))]
    hint_types = {s.hint_type for s in samples}
    assert "dir_hint" in hint_types
    assert "neutral_anchor" in hint_types
    for s in samples:
        if s.hint_type == "neutral_anchor":
            assert "pkg/helper.py" in s.prompt
        if s.hint_type == "dir_hint":
            assert "`pkg/`" in s.prompt

    # Harness profile randomization covers all 7 profiles
    assert len({s.harness_profile for s in samples}) == 7

    # Budget randomization varies max_turns, max_parallel_calls, and max_total_calls
    assert len({s.max_turns for s in samples}) >= 3
    assert len({s.max_parallel_calls for s in samples}) >= 3
    assert len({s.max_total_calls for s in samples}) >= 3
    for s in samples:
        if s.max_total_calls is not None and s.max_turns is not None:
            assert s.max_total_calls >= s.max_turns + 1

    # GroupedBatchSampler keeps batch repos coherent
    sampler = GroupedBatchSampler(ds, batch_size=8)
    batches = list(sampler.iter_batches(epoch=0))
    assert sum(len(b) for b in batches) == 40
    single_repo_batches = sum(1 for b in batches if len({s.repo for s in b}) == 1)
    assert single_repo_batches >= 3


def test_checkout_pool_and_multiturn_parallel_env(tmp_path: Path):
    repos_dir, oid = _make_bare_repo(tmp_path)
    pool = CheckoutPool(repos_dir=repos_dir, mount_dir=tmp_path / "shm_pool", max_entries=4)

    # Verify extracted tree has NO .git directory and stripped binary logo.png
    with pool.acquire("org/demo", oid) as root:
        assert not (root / ".git").exists()
        assert not (root / "logo.png").exists()
        assert (root / "pkg" / "engine.py").exists()
    assert pool.misses == 1 and pool.hits == 0

    # Second acquire hits LRU cache
    with pool.acquire("org/demo", oid):
        pass
    assert pool.hits == 1

    # Add a second commit to bare repo (modify engine.py, add new_mod.py, delete helper.py) and verify incremental switch
    work2 = tmp_path / "work2"
    _git(["clone", str(repos_dir / "org__demo.git"), str(work2)], tmp_path)
    _git(["config", "user.email", "t@example.com"], work2)
    _git(["config", "user.name", "Test"], work2)
    (work2 / "pkg" / "engine.py").write_text("def run_step_v2():\n    return 42\n", encoding="utf-8")
    (work2 / "pkg" / "new_mod.py").write_text("X = 1\n", encoding="utf-8")
    (work2 / "pkg" / "helper.py").unlink()
    _git(["add", "-A"], work2)
    _git(["commit", "-m", "v2"], work2)
    _git(["push", "origin", "HEAD"], work2)
    oid2 = _git(["rev-parse", "HEAD"], work2)

    with pool.acquire("org/demo", oid2) as root2:
        assert not (root2 / ".git").exists()
        assert not (root2 / "logo.png").exists()
        assert not (root2 / "pkg" / "helper.py").exists()
        assert (root2 / "pkg" / "new_mod.py").exists()
        assert "run_step_v2" in (root2 / "pkg" / "engine.py").read_text(encoding="utf-8")
    assert pool.incremental_switches == 1

    # Switch back to oid1 incrementally so downstream rollout test sees original tree
    with pool.acquire("org/demo", oid) as root_back:
        assert (root_back / "pkg" / "helper.py").exists()
        assert not (root_back / "pkg" / "new_mod.py").exists()
    assert pool.incremental_switches == 2

    # Run a 2-turn parallel rollout under Claude Code harness
    ds_path = tmp_path / "one.jsonl"
    ds_path.write_text(
        json.dumps(
            {
                "task_id": "org__demo-1",
                "repo": "org/demo",
                "base_commit": oid,
                "language": "python",
                "query_type": "real_pr",
                "changed_lines": 10,
                "query": "where is run_step defined?",
                "query_terse_ide": "where is run_step defined?",
                "gt_files": ["pkg/engine.py"],
                "gt_spans": [{"file": "pkg/engine.py", "start": 3, "end": 4, "symbol": "run_step"}],
                "neutral_files": ["pkg/helper.py"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    sample = MLEgrepDataset(ds_path).get_sample(0, profile_override="claude_code", style_override="query_terse_ide")

    with MLEgrepEnv(pool=pool, max_turns=4, max_parallel_calls=8) as env:
        msgs, tools = env.reset(sample)
        assert len(msgs) == 2 and len(tools) == 4

        # Turn 1: 2 parallel calls (Grep + Read)
        r1 = env.step(
            [
                {"id": "c1", "function": {"name": "Grep", "arguments": json.dumps({"pattern": "run_step"})}},
                {"id": "c2", "function": {"name": "Read", "arguments": json.dumps({"file_path": "pkg/engine.py", "offset": 1, "limit": 20})}},
            ]
        )
        assert not r1.done
        assert len(r1.tool_messages) == 2
        assert "pkg/engine.py" in r1.tool_messages[0]["content"]
        assert "def run_step" in r1.tool_messages[1]["content"]

        # Turn 2: SubmitSpans including neutral_file helper.py (no precision penalty!)
        r2 = env.step(
            [
                {
                    "id": "c3",
                    "function": {
                        "name": "SubmitSpans",
                        "arguments": json.dumps(
                            {
                                "spans": [
                                    {"file": "pkg/engine.py", "start": 3, "end": 4},
                                    {"file": "pkg/helper.py", "start": 1, "end": 2},
                                ]
                            }
                        ),
                    },
                }
            ]
        )
        assert r2.done and r2.reward is not None
        assert r2.reward.f1_file == 1.0
        assert r2.reward.f1_line == 1.0
        assert r2.reward.total_reward >= 0.96  # 1.0 - 0.03 turn penalty for 2 turns

    # Verify max_total_calls budget enforcement & BUDGET ALERT trigger when 1 call remains
    tight_sample = MLEgrepDataset(ds_path).get_sample(
        0,
        profile_override="claude_code",
        style_override="query_terse_ide",
        max_turns_override=5,
        max_parallel_calls_override=2,
        max_total_calls_override=3,
    )
    with MLEgrepEnv(pool=pool) as env:
        msgs, _ = env.reset(tight_sample)
        assert "at most 3 total tool calls" in msgs[0]["content"]
        assert "up to 2 parallel tool calls" in msgs[0]["content"]

        # Send 3 calls when cap is 2/turn -> 3rd gets SKIPPED, 2 used, 1 left -> BUDGET ALERT!
        step1 = env.step(
            [
                {"id": "t1", "function": {"name": "Grep", "arguments": json.dumps({"pattern": "run_step"})}},
                {"id": "t2", "function": {"name": "Read", "arguments": json.dumps({"file_path": "pkg/engine.py", "offset": 1, "limit": 20})}},
                {"id": "t3", "function": {"name": "Glob", "arguments": json.dumps({"pattern": "**/*.py"})}},
            ]
        )
        assert not step1.done
        assert len(step1.tool_messages) == 3
        assert step1.tool_messages[2]["content"].startswith("SKIPPED:")
        assert "BUDGET ALERT" in step1.tool_messages[-1]["content"]
        assert "1/3 tool call left" in step1.tool_messages[-1]["content"]

        # Calling a non-submit tool on the final 3rd call exhausts total calls -> max_calls_reached
        step2 = env.step(
            [{"id": "t4", "function": {"name": "Glob", "arguments": json.dumps({"pattern": "**/*.py"})}}]
        )
        assert step2.done
        assert step2.info["reason"] == "max_calls_reached"
        assert step2.info["max_total_calls"] == 3

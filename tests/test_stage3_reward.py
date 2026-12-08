"""Stage 3 reward: formula cases, reward-hacking guards in MLEgrepEnv, and online/offline replay parity."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import pytest

from mle_grep_env.checkout_pool import CheckoutPool
from mle_grep_env.dataloader import TrainingSample
from mle_grep_env.env import MLEgrepEnv
from mle_grep_env.integrations.verl_agent_loop import build_verl_reward_extra
from mle_grep_env.replay import parse_episode_record, score_episode
from mle_grep_env.reward import RewardConfig, compute_reward
from mle_grep_env.tool_schemas import get_profile
from mle_grep_env.tools import ReadSpan
from mle_grep_env.utils import normalize_rel_path

SIMPLE = RewardConfig.stage3_simple()


def _git(args: list[str], cwd: Path) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


@pytest.fixture
def pool_and_commit(tmp_path: Path) -> tuple[CheckoutPool, str]:
    repos_dir = tmp_path / "repos"
    repos_dir.mkdir()
    bare = repos_dir / "org__demo.git"
    _git(["init", "--bare", str(bare)], tmp_path)
    work = tmp_path / "work"
    _git(["clone", str(bare), str(work)], tmp_path)
    _git(["config", "user.email", "t@example.com"], work)
    _git(["config", "user.name", "Test"], work)
    (work / "pkg").mkdir()
    lines = [f"line_{i:03d} = {i}" for i in range(1, 121)]
    lines[94] = "def target_bug():"
    lines[95] = "    return 42"
    (work / "pkg" / "engine.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for k in range(12):
        (work / "pkg" / f"m{k}.py").write_text(f"VAL_{k} = {k}\n", encoding="utf-8")
    _git(["add", "-A"], work)
    _git(["commit", "-m", "init"], work)
    _git(["push", "origin", "HEAD"], work)
    pool = CheckoutPool(repos_dir=repos_dir, mount_dir=tmp_path / "shm_pool", max_entries=2)
    return pool, _git(["rev-parse", "HEAD"], work)


def _sample(oid: str, *, unanswerable: bool = False) -> TrainingSample:
    return TrainingSample(
        task_id="org__demo-1",
        repo="org/demo",
        base_commit=oid,
        language="python",
        query_type="unanswerable" if unanswerable else "real_pr",
        changed_lines=0 if unanswerable else 2,
        prompt="Find nonexistent_flag_xyz" if unanswerable else "Find target_bug",
        query_source_col="query_terse_ide",
        hint_type="none",
        gt_files=[] if unanswerable else ["pkg/engine.py"],
        gt_spans=[] if unanswerable else [{"file": "pkg/engine.py", "start": 95, "end": 96}],
        neutral_files=[],
        harness_profile="pi",
    )


def _call(cid: str, name: str, **args) -> dict:
    return {"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}


def _submit(cid: str, *spans: tuple[str, int, int]) -> dict:
    return _call(cid, "submit_spans", spans=[{"file": f, "start": s, "end": e} for f, s, e in spans])


def _assert_replay_parity(env: MLEgrepEnv, res, cfg: RewardConfig) -> None:
    """Re-score the record the env emitted and check it matches the online reward exactly."""
    row = {
        "task_id": env.state.sample.task_id,
        "gt_files": list(env.state.sample.gt_files),
        "submitted_spans": list(env.state.submitted_spans or []),
        "info": dict(res.info),
        "reward": res.reward.to_dict(),
    }
    replayed = score_episode(parse_episode_record(row), cfg)
    assert math.isclose(res.reward.total_reward, replayed, abs_tol=1e-12)


def test_reward_formula_cases():
    # Span-level GT_read_submitted: read all 3 GT spans, submit only the first.
    gt3 = [{"file": "pkg/a.py", "start": a, "end": a + 20} for a in (10, 100, 200)]
    bd = compute_reward([{"file": "pkg/a.py", "start": 10, "end": 30}], ["pkg/a.py"], gt3, read_spans=[ReadSpan("pkg/a.py", 1, 250)], cfg=SIMPLE)
    assert math.isclose(bd.gt_spans_read_ratio, 1.0) and math.isclose(bd.gt_spans_read_submitted_ratio, 1 / 3)
    assert math.isclose(bd.total_reward, (1.0 + 0.5 + 1 / 3) / 3, abs_tol=1e-12)  # (F2_file + F1_line + GT_read) / 3

    # Read both GT files but submit one: unsubmitted GT reads earn nothing.
    two_gt = [{"file": "pkg/encoder.py", "start": 10, "end": 19}, {"file": "pkg/decoder.py", "start": 20, "end": 29}]
    bd = compute_reward(
        [two_gt[0]], ["pkg/encoder.py", "pkg/decoder.py"], two_gt,
        read_spans=[ReadSpan("pkg/encoder.py", 1, 30), ReadSpan("pkg/decoder.py", 1, 40)], cfg=SIMPLE,
    )
    assert math.isclose(bd.gt_spans_read_submitted_ratio, 0.5)
    assert math.isclose(bd.total_reward, (5 / 9 + 2 / 3 + 0.5) / 3, abs_tol=1e-12)

    gt = [{"file": "pkg/a.py", "start": 50, "end": 99}]
    read_all = [ReadSpan("pkg/a.py", 1, 200)]

    def score(start: int, end: int, reads=read_all, cfg=SIMPLE) -> float:
        return compute_reward([{"file": "pkg/a.py", "start": start, "end": end}], ["pkg/a.py"], gt, read_spans=reads, cfg=cfg).total_reward

    assert score(1, 1) == 0.0  # right file, no GT line: zero under stage3_simple
    assert score(50, 74) > score(1, 195) + 0.08  # a tight half beats a bloated dump
    assert score(50, 99, reads=[]) == 0.0  # unread submissions earn nothing
    assert score(1, 1000, reads=[ReadSpan("pkg/a.py", 1, 1)]) == 0.0  # read 1 line, submit 1000

    # Read clipping: credit counts read ∩ submitted lines; precision counts everything submitted.
    bd = compute_reward(
        [{"file": "pkg/a.py", "start": 1, "end": 120}], ["pkg/a.py"], [{"file": "pkg/a.py", "start": 20, "end": 100}],
        read_spans=[ReadSpan("pkg/a.py", 1, 65)], cfg=SIMPLE,
    )
    assert math.isclose(bd.line_recall, 46 / 81) and math.isclose(bd.line_precision, 46 / 120)

    # stage3_dense: partial credit for a read GT file with no line hit, but still zero for unread spam.
    dense = RewardConfig.stage3_dense()
    assert 0.0 < score(1, 1, cfg=dense) < score(50, 74, cfg=dense)
    assert score(50, 99, reads=[], cfg=dense) == 0.0

    # No submission scores 0 (no timeout penalty); teacher mode scores span_score without read clipping.
    assert compute_reward([], ["pkg/a.py"], gt, did_submit=False, cfg=SIMPLE).total_reward == 0.0
    bd = compute_reward([{"file": "pkg/a.py", "start": 50, "end": 99}], ["pkg/a.py"], gt, cfg=RewardConfig.teacher_mode())
    assert bd.total_reward == bd.span_score and math.isclose(bd.span_score, 1.0)


def test_presets(monkeypatch: pytest.MonkeyPatch):
    assert RewardConfig() == RewardConfig.stage3_dense()
    monkeypatch.setenv("MLE_GREP_REWARD_PRESET", "stage3_simple")
    assert RewardConfig.from_env() == SIMPLE
    monkeypatch.delenv("MLE_GREP_REWARD_PRESET")
    assert RewardConfig.from_env() == RewardConfig.stage3_dense()
    assert RewardConfig.from_preset("teacher").max_submit_files is None
    with pytest.raises(ValueError):
        RewardConfig.from_preset("u1_v2")


def test_env_answerable_guards(pool_and_commit):
    pool, oid = pool_and_commit
    with MLEgrepEnv(pool=pool, max_turns=4, max_parallel_calls=8, reward_cfg=SIMPLE) as env:
        msgs, tools = env.reset(_sample(oid))
        sys_txt = msgs[0]["content"]
        assert "spans=[]" in sys_txt and "0 score" in sys_txt and "confidence" not in sys_txt
        submit = next(t for t in tools if t["function"]["name"] == "submit_spans")
        assert submit["function"]["parameters"]["required"] == ["spans"]

        assert not env.step([_call("r1", "read", path="pkg/engine.py", offset=90, limit=20)]).done
        r7 = env.step([_submit("s7", *[(f"pkg/m{i}.py", 1, 1) for i in range(7)])])
        assert not r7.done and "max 6" in r7.tool_messages[0]["content"]
        res = env.step([_submit("s2", ("/pkg/engine.py", 95, 96))])  # leading "/" is normalized
        assert res.done and math.isclose(res.reward.total_reward, 1.0)
        _assert_replay_parity(env, res, SIMPLE)

    # Over-budget turns keep the submit call and the original tool-call order.
    with MLEgrepEnv(pool=pool, max_turns=4, max_parallel_calls=2, reward_cfg=SIMPLE) as env:
        env.reset(_sample(oid))
        res = env.step([_call("c0", "grep", pattern="target_bug"), _call("c1", "grep", pattern="x"), _submit("c2", ("pkg/engine.py", 95, 96))])
        assert res.done and res.reward.total_reward == 0.0  # the span was never read
        assert [m["tool_call_id"] for m in res.tool_messages] == ["c0", "c1", "c2"]
        assert "SKIPPED:" in res.tool_messages[1]["content"]

    # Bool arguments are malformed and still use up the call budget; a null byte is a clean tool error.
    with MLEgrepEnv(pool=pool, max_turns=5, max_parallel_calls=4, max_total_calls=5, reward_cfg=SIMPLE) as env:
        env.reset(_sample(oid))
        res = env.step([_call("b1", "read", path="pkg/engine.py", offset=True, limit=5), _submit("b2", ("pkg/engine.py", True, True))])
        assert not res.done and all("ERROR:" in m["content"] for m in res.tool_messages[:2])
        assert env.state.total_tool_calls == 2 and "LOW CALL BUDGET" in res.tool_messages[-1]["content"]
        res = env.step([_call("n1", "read", path="pkg/engine.py\x00", offset=1, limit=5)])
        assert "null byte" in res.tool_messages[0]["content"].lower() and env.state.explore_calls == 0


@pytest.mark.parametrize(
    ("turn1", "expected"),
    [
        ([_call("g0", "find", pattern="*zzzz_nonexistent*")], 0.0),  # one lazy search
        ([_call("e1", "read", path="NO_SUCH_FILE.py"), _call("e2", "ls", path=".")], 0.0),  # errors and ls don't count
        ([_call("g1", "grep", pattern="target_bug"), _call("g2", "grep", pattern="nonexistent_xyz")], 0.0),  # grep hit, nothing read
        ([_call("g1", "grep", pattern="target_bug"), _call("r1", "read", path="pkg/engine.py", offset=90, limit=20)], 1 / 3),
        ([_call("g1", "grep", pattern="nonexistent_flag_xyz"), _call("g2", "find", pattern="*nonexistent*")], 1 / 3),
        ([_call("f1", "find", pattern="*.py"), _call("g1", "grep", pattern="nonexistent_flag_xyz")], 1 / 3),  # glob hits aren't grep hits
    ],
)
def test_env_unanswerable_abstention(pool_and_commit, turn1, expected):
    pool, oid = pool_and_commit
    with MLEgrepEnv(pool=pool, max_turns=4, max_parallel_calls=8, reward_cfg=SIMPLE) as env:
        env.reset(_sample(oid, unanswerable=True))
        env.step(turn1)
        res = env.step([_submit("s1")])
        assert res.done and math.isclose(res.reward.total_reward, expected, abs_tol=1e-12)
        _assert_replay_parity(env, res, SIMPLE)


def test_same_turn_search_does_not_count_for_abstention(pool_and_commit):
    pool, oid = pool_and_commit
    with MLEgrepEnv(pool=pool, max_turns=4, max_parallel_calls=8, reward_cfg=SIMPLE) as env:
        env.reset(_sample(oid, unanswerable=True))
        env.step([_call("g1", "grep", pattern="nonexistent_flag_xyz")])
        res = env.step([_submit("s1")])
        m = build_verl_reward_extra(res.reward, env.state, assistant_turns=2)
        assert (m["one_call_quit"], m["zero_call_quit"], m["effective_explore_calls"], m["total_tool_calls"]) == (1.0, 0.0, 1.0, 2.0)

    with MLEgrepEnv(pool=pool, max_turns=4, max_parallel_calls=8, reward_cfg=SIMPLE) as env:
        env.reset(_sample(oid, unanswerable=True))
        res = env.step([_call("g1", "grep", pattern="nonexistent_flag_xyz"), _submit("s1")])
        m = build_verl_reward_extra(res.reward, env.state, assistant_turns=1)
        assert (m["one_call_quit"], m["zero_call_quit"], m["effective_explore_calls"]) == (0.0, 1.0, 0.0)
        assert res.reward.total_reward == 0.0


def test_submit_path_validation():
    assert normalize_rel_path("./.github/workflows/ci.yml") == ".github/workflows/ci.yml"
    assert normalize_rel_path("/pkg/./engine.py") == "pkg/engine.py"
    prof = get_profile("pi")
    assert prof.normalize_call("grep", {"pattern": "foo", "limit": True})[1] is not None
    assert prof.normalize_call("find", {"pattern": "*.py", "limit": True})[1] is not None
    assert prof.normalize_call("submit_spans", {"spans": [{"file": "../escape.py", "start": 1, "end": 1}]})[1] is not None

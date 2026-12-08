"""End-to-end integration tests for veRL RL adapter and `TrainingSample.from_verl_row`."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

from mle_grep_env.dataloader import TrainingSample
from mle_grep_env.integrations.verl_adapter import build_verl_row, compute_score, prepare_verl_parquet
from mle_grep_env.reward import RewardConfig
from mle_grep_env.tool_schemas import get_profile

REPO_ROOT = Path(__file__).resolve().parents[1]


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
        "from pkg.helper import clamp\n\ndef run_step(n: int) -> int:\n    return clamp(n)\n",
        encoding="utf-8",
    )
    _git(["add", "."], work)
    _git(["commit", "-m", "init"], work)
    oid = _git(["rev-parse", "HEAD"], work)
    repos_dir = tmp_path / "repos"
    repos_dir.mkdir()
    _git(["clone", "--bare", str(work), str(repos_dir / "org__demo.git")], tmp_path)
    return repos_dir, oid


def _write_mini_dataset(tmp_path: Path, oid: str) -> Path:
    ds_path = tmp_path / "mini.jsonl"
    row = {
        "task_id": "org__demo-1",
        "repo": "org/demo",
        "base_commit": oid,
        "language": "python",
        "query_type": "real_pr",
        "changed_lines": 10,
        "paths_scrubbed": True,
        "query": "where is run_step defined?",
        "query_terse_ide": "where is run_step defined?",
        "query_noisy_casual": "find run_step",
        "query_symptom_debug": "run_step bug",
        "query_agent_handoff": "locate run_step",
        "query_feature_plan": "update run_step",
        "query_arch_how": "how does run_step work?",
        "gt_files": ["pkg/engine.py"],
        "gt_spans": [{"file": "pkg/engine.py", "start": 3, "end": 4, "symbol": "run_step"}],
        "neutral_files": ["pkg/helper.py"],
    }
    ds_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return ds_path


def test_verl_parquet_export_and_compute_score_requires_env_info(tmp_path: Path):
    _, oid = _make_bare_repo(tmp_path)
    ds_path = _write_mini_dataset(tmp_path, oid)

    verl_parquet = tmp_path / "verl_train.parquet"
    assert prepare_verl_parquet(ds_path, verl_parquet, profiles=["pi"]) == 1
    rows = pq.read_table(verl_parquet).to_pylist()
    assert rows[0]["data_source"] == "mle_grep"
    assert rows[0]["prompt"][0]["role"] == "system"
    gt = json.loads(rows[0]["reward_model"]["ground_truth"])
    assert gt["gt_files"] == ["pkg/engine.py"]

    # compute_score only scores env-reported episodes; raw transcript text is rejected
    with pytest.raises(RuntimeError, match="submitted_spans"):
        compute_score("mle_grep", "<tool_call>{}</tool_call>", gt, {"harness_profile": "pi"})


def test_verl_tools_yaml_matches_stage3_schemas():
    """veRL measures prompt length with configs/train/tools.yaml, so it must hold the tools the model sees."""
    tools = yaml.safe_load((REPO_ROOT / "configs/train/tools.yaml").read_text(encoding="utf-8"))["tools"]
    assert [t["tool_schema"] for t in tools] == get_profile("pi").get_openai_tools(stage3=True)


def test_verl_compute_score_stage3_simple_and_sample_from_verl_row(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MLE_GREP_REWARD_PRESET", "stage3_simple")

    gt_ans = {"gt_files": ["pkg/engine.py"], "gt_spans": [{"file": "pkg/engine.py", "start": 3, "end": 4}]}
    score_ans = compute_score(
        "mle_grep",
        "",
        gt_ans,
        {
            "submitted_spans": [{"file": "pkg/engine.py", "start": 3, "end": 4}],
            "read_spans": [{"file": "pkg/engine.py", "start": 1, "end": 10}],
            "did_submit": True,
            "explore_calls": 1,
            "read_calls": 1,
        },
    )
    assert math.isclose(score_ans, 1.0, abs_tol=1e-12)

    gt_unans = {"gt_files": [], "gt_spans": []}
    score_abstain_ok = compute_score(
        "mle_grep",
        "",
        gt_unans,
        {"submitted_spans": [], "did_submit": True, "explore_calls": 2, "read_calls": 0},
    )
    assert math.isclose(score_abstain_ok, 1.0 / 3.0, abs_tol=1e-12)

    score_abstain_blind = compute_score(
        "mle_grep",
        "",
        gt_unans,
        {
            "submitted_spans": [],
            "did_submit": True,
            "explore_calls": 2,
            "read_calls": 0,
            "grep_returned_hits": True,
        },
    )
    assert score_abstain_blind == 0.0

    sample = TrainingSample.from_verl_row(
        {
            "raw_prompt": [{"role": "user", "content": "Repository: org/demo\n\nFind run_step"}],
            "extra_info": {
                "task_id": "t1",
                "repo": "org/demo",
                "base_commit": "abc123",
                "harness_profile": "pi",
                "max_total_calls": -1,
            },
            "reward_model": {
                "ground_truth": json.dumps({
                    "gt_files": ["pkg/engine.py"],
                    "gt_spans": [{"file": "pkg/engine.py", "start": 3, "end": 4}],
                })
            },
        },
        strip_repo_prefix=True,
    )
    assert sample.prompt == "Find run_step"
    assert sample.max_total_calls is None


def test_build_verl_row_matches_stage3_system_prompt():
    cfg = RewardConfig.stage3_dense()
    row = build_verl_row(
        idx=0,
        task_id="org__demo-2",
        repo="org/demo",
        base_commit="abc123",
        language="python",
        prompt_text="Locate run_step.",
        harness_profile="codex",
        query_source_col="query_terse_ide",
        hint_type="none",
        gt_files=[],
        gt_spans=[],
        neutral_files=[],
        max_turns=8,
        max_parallel_calls=6,
        max_total_calls=32,
        reward_cfg=cfg,
    )
    expected = get_profile("codex").build_system_prompt(
        max_turns=8,
        max_parallel_calls=6,
        max_total_calls=32,
        stage3=True,
        max_submit_files=cfg.max_submit_files,
    )
    assert row["prompt"][0]["content"] == expected
    assert "confidence" not in row["prompt"][0]["content"].lower()
    assert "ruling them out" in row["prompt"][0]["content"]
    assert "do NOT substitute" in row["prompt"][0]["content"]
    tools = get_profile("codex").get_openai_tools(stage3=True)
    sub = next(t for t in tools if t["function"]["name"] == "finish")
    assert "spans=[]" in sub["function"]["description"]
    assert sub["function"]["parameters"]["required"] == ["spans"]
    assert "confidence" not in sub["function"]["parameters"]["properties"]
    assert row["extra_info"]["is_unanswerable"] is True


def test_run_openai_rollout_forwards_top_p_and_preserves_reasoning_content(monkeypatch) -> None:
    """K2-Horizon Jinja template requires an explicit string reasoning_content on every assistant turn."""
    from types import SimpleNamespace

    from mle_grep_env.dataloader import TrainingSample
    from mle_grep_env.env import StepResult, run_openai_rollout
    from mle_grep_env.reward import RewardBreakdown

    captured_payloads: list[dict] = []

    responses = [
        # Turn 1: stray </ifm|think> at end of reasoning_content (SGLang 0.5.23 K2V3Detector effort=medium quirk)
        {"content": "", "reasoning_content": "plan step 1</ifm|think>", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "grep", "arguments": "{}"}}]},
        # Turn 2: None reasoning_content with final submit — must still preserve string ""
        {"content": "", "reasoning_content": None, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "submit_spans", "arguments": '{"spans": []}'}}]},
    ]

    def fake_chat(client, model, messages, **params):
        import copy
        captured_payloads.append(copy.deepcopy({"model": model, "messages": messages, **params}))
        return responses[len(captured_payloads) - 1]

    monkeypatch.setattr("mle_grep_env.env.chat", fake_chat)

    class DummyEnv:
        def __init__(self) -> None:
            self.turns = 0
            self.state = SimpleNamespace(submitted_spans=[])

        def reset(self, sample):
            return [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}], [{"type": "function", "function": {"name": "grep"}}]

        def step(self, tool_calls):
            self.turns += 1
            if self.turns == 1:
                return StepResult(tool_messages=[{"role": "tool", "tool_call_id": "c1", "content": "ok"}], done=False, reward=None, info={})
            rb = RewardBreakdown(
                total_reward=0.0, span_score=0.0, f1_file=0.0, file_precision=0.0, file_recall=0.0,
                f1_span_hit=0.0, span_hit_precision=0.0, span_hit_recall=0.0, f1_line=0.0,
                line_precision=0.0, line_recall=0.0, gt_spans_read_ratio=0.0, gt_spans_read_submitted_ratio=0.0,
                turns_used=2,
            )
            return StepResult(tool_messages=[{"role": "tool", "tool_call_id": "c2", "content": "done"}], done=True, reward=rb, info={"reason": "submitted"})

        def close(self) -> None:
            pass

    sample = TrainingSample(
        task_id="t1", repo="org/repo", base_commit="abc", language="python",
        query_type="test", changed_lines=0,
        prompt="q", gt_files=[], gt_spans=[], neutral_files=[], harness_profile="pi",
        query_source_col="q", hint_type="none",
    )
    out = run_openai_rollout(
        env=DummyEnv(),
        sample=sample,
        client=None,
        model="k2-test",
        temperature=0.6,
        top_p=0.95,
        max_tokens=3072,
        chat_template_kwargs={"reasoning_effort": "medium", "tool_call_format": "xml"},
        include_transcript=True,
    )
    assert len(captured_payloads) == 2
    assert captured_payloads[0]["top_p"] == 0.95
    assert captured_payloads[0]["max_tokens"] == 3072
    # Turn 2 payload must include assistant turn 1 with stripped reasoning_content (no stray </ifm|think>)
    turn1_asst = captured_payloads[1]["messages"][2]
    assert turn1_asst["role"] == "assistant"
    assert turn1_asst["reasoning_content"] == "plan step 1"
    assert out["transcript"][-2]["reasoning_content"] == ""

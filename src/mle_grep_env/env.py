"""Multi-turn parallel read-only RL environment (`MLEgrepEnv`) and OpenAI rollout runner."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

from mle_grep_env.checkout_pool import CheckoutLease, CheckoutPool
from mle_grep_env.dataloader import TrainingSample
from mle_grep_env.llm import chat
from mle_grep_env.reward import RewardBreakdown, RewardConfig, compute_reward
from mle_grep_env.tool_schemas import HarnessProfile, get_profile
from mle_grep_env.tools import ReadOnlyToolExecutor, ReadSpan
from mle_grep_env.utils import env_int, format_budget_alert

logger = logging.getLogger(__name__)

_SHARED_POOL_LOCK = threading.Lock()
_SHARED_TOOL_POOL: ThreadPoolExecutor | None = None


def _get_shared_tool_pool() -> ThreadPoolExecutor:
    """Process-wide bounded thread pool for parallel tool calls (avoids per-episode thread churn)."""
    global _SHARED_TOOL_POOL
    if _SHARED_TOOL_POOL is None:
        with _SHARED_POOL_LOCK:
            if _SHARED_TOOL_POOL is None:
                workers = max(8, env_int("MLE_GREP_TOOL_THREADS", 32))
                _SHARED_TOOL_POOL = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="mle-tool")
    return _SHARED_TOOL_POOL


@dataclass
class EpisodeState:
    sample: TrainingSample
    profile: HarnessProfile
    max_turns: int = 5
    max_parallel_calls: int = 8
    max_total_calls: int | None = None
    turns_used: int = 0
    total_tool_calls: int = 0
    duplicate_calls: int = 0
    malformed_calls: int = 0
    nudges_count: int = 0
    checkout_ms: float = 0.0
    tool_ms: float = 0.0
    seen_signatures: set[str] = field(default_factory=set)
    read_spans: list[ReadSpan] = field(default_factory=list)
    explore_calls: int = 0
    read_calls: int = 0
    grep_returned_hits: bool = False
    submitted_spans: list[dict[str, Any]] | None = None
    submitted_note: str | None = None
    submit_prior_read_spans: list[ReadSpan] | None = None
    submit_prior_explore_calls: int | None = None
    submit_prior_read_calls: int | None = None
    submit_prior_grep_returned_hits: bool | None = None
    done: bool = False
    reward: RewardBreakdown | None = None


@dataclass
class StepResult:
    tool_messages: list[dict[str, Any]]
    done: bool
    reward: RewardBreakdown | None
    info: dict[str, Any]


class MLEgrepEnv:
    """Multi-turn, parallel tool-calling RL environment backed by `/dev/shm` bare-repo checkouts."""

    def __init__(
        self,
        pool: CheckoutPool,
        max_turns: int = 5,
        max_parallel_calls: int = 8,
        max_total_calls: int | None = None,
        max_output_lines: int = 25,
        max_output_chars: int = 1_800,
        max_read_lines: int = 65,
        max_read_chars: int = 2_800,
        reward_cfg: RewardConfig = RewardConfig(),
    ) -> None:
        self.pool = pool
        self.max_turns = max(1, max_turns)
        self.max_parallel_calls = max(1, max_parallel_calls)
        self.max_total_calls = max(1, max_total_calls) if max_total_calls is not None else None
        self.max_output_lines = max_output_lines
        self.max_output_chars = max_output_chars
        self.max_read_lines = max_read_lines
        self.max_read_chars = max_read_chars
        self.reward_cfg = reward_cfg

        self._lease: CheckoutLease | None = None
        self._executor: ReadOnlyToolExecutor | None = None
        self.state: EpisodeState | None = None

    def reset(self, sample: TrainingSample) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Acquire `/dev/shm` checkout for `(sample.repo, sample.base_commit)` and return `(messages, tools)`."""
        self.close()
        profile = get_profile(sample.harness_profile)
        ep_max_turns = max(1, sample.max_turns) if sample.max_turns is not None else self.max_turns
        ep_max_parallel = (
            max(1, sample.max_parallel_calls) if sample.max_parallel_calls is not None else self.max_parallel_calls
        )
        ep_max_total = max(1, sample.max_total_calls) if sample.max_total_calls is not None else self.max_total_calls

        t0 = time.perf_counter()
        self._lease = self.pool.acquire(sample.repo, sample.base_commit)
        checkout_ms = (time.perf_counter() - t0) * 1000.0
        self._executor = ReadOnlyToolExecutor(
            repo_root=self._lease.path,
            max_output_lines=self.max_output_lines,
            max_output_chars=self.max_output_chars,
            max_read_lines=self.max_read_lines,
            max_read_chars=self.max_read_chars,
        )
        self.state = EpisodeState(
            sample=sample,
            profile=profile,
            max_turns=ep_max_turns,
            max_parallel_calls=ep_max_parallel,
            max_total_calls=ep_max_total,
            checkout_ms=checkout_ms,
        )

        stage3 = not self.reward_cfg.teacher
        messages = [
            {
                "role": "system",
                "content": profile.build_system_prompt(
                    max_turns=ep_max_turns,
                    max_parallel_calls=ep_max_parallel,
                    max_total_calls=ep_max_total,
                    prompt_variant=sample.system_prompt_variant,
                    stage3=stage3,
                    max_submit_files=self.reward_cfg.max_submit_files,
                ),
            },
            {"role": "user", "content": f"Repository: {sample.repo}\n\n{sample.prompt}"},
        ]
        return messages, profile.get_openai_tools(stage3=stage3)

    def step(self, tool_calls: Sequence[dict[str, Any]]) -> StepResult:
        """Execute a turn of up to `max_parallel_calls` tool calls in parallel and update episode state."""
        if self.state is None or self._executor is None:
            raise RuntimeError("Call reset(sample) before step().")
        if self.state.done:
            raise RuntimeError("Episode already finished; call reset(sample) to start a new episode.")

        st = self.state
        st.turns_used += 1

        if not tool_calls:
            return self._handle_no_tool_calls(st)

        incoming = list(tool_calls)
        cap_this_turn = st.max_parallel_calls
        if st.max_total_calls is not None:
            cap_this_turn = min(cap_this_turn, max(0, st.max_total_calls - st.total_tool_calls))

        original_len = len(incoming)
        kept_indices = list(range(original_len))
        dropped_by_idx: dict[int, tuple[str, str]] = {}
        if original_len > cap_this_turn:
            # Always preserve a submit call while keeping original tool_call index order in `tool_messages`.
            submit_idx = next(
                (
                    i
                    for i, tc in enumerate(incoming)
                    if _unpack_tool_call(tc, i, st.turns_used)[1] == st.profile.submit_tool_name
                ),
                None,
            )
            if submit_idx is not None and submit_idx >= cap_this_turn > 0:
                kept_set = set(range(cap_this_turn - 1)) | {submit_idx}
            else:
                kept_set = set(range(cap_this_turn))
            kept_indices = [i for i in range(original_len) if i in kept_set]
            for i in range(original_len):
                if i not in kept_set:
                    cid, nm, _ = _unpack_tool_call(incoming[i], i, st.turns_used)
                    dropped_by_idx[i] = (cid, nm)

        # Snapshot strictly earlier-turn reads/searches BEFORE this turn executes.
        prior_read_spans = list(st.read_spans)
        prior_explore_calls = st.explore_calls
        prior_read_calls = st.read_calls
        prior_grep_returned_hits = st.grep_returned_hits

        parsed_items: list[tuple[int, str, str, Any | None, str | None, bool]] = []
        for orig_idx in kept_indices:
            call_id, name, raw_args = _unpack_tool_call(incoming[orig_idx], orig_idx, st.turns_used)
            canonical, err = st.profile.normalize_call(name, raw_args, max_submit_files=self.reward_cfg.max_submit_files)

            st.total_tool_calls += 1
            if err is not None or canonical is None:
                st.malformed_calls += 1
                parsed_items.append((orig_idx, call_id, name, None, err or "Malformed tool call", False))
            else:
                is_dup = canonical.canonical_signature in st.seen_signatures
                if is_dup:
                    st.duplicate_calls += 1
                else:
                    st.seen_signatures.add(canonical.canonical_signature)
                parsed_items.append((orig_idx, call_id, name, canonical, None, is_dup))

        exec_indices = [i for i, item in enumerate(parsed_items) if item[3] is not None]
        exec_results: dict[int, Any] = {}
        t_exec0 = time.perf_counter()
        if len(exec_indices) == 1:
            i0 = exec_indices[0]
            exec_results[i0] = self._executor.execute(parsed_items[i0][3])
        elif len(exec_indices) > 1:
            pool = _get_shared_tool_pool()
            futs = {pool.submit(self._executor.execute, parsed_items[i][3]): i for i in exec_indices}
            for fut, i in futs.items():
                exec_results[i] = fut.result()
        st.tool_ms += (time.perf_counter() - t_exec0) * 1000.0

        msg_by_orig_idx: dict[int, dict[str, Any]] = {}
        submitted_this_turn = False
        for i, (orig_idx, call_id, name, canonical, err, is_dup) in enumerate(parsed_items):
            if err is not None or canonical is None:
                content = f"ERROR: {err}"
            else:
                res = exec_results[i]
                content = res.output
                if res.read_span is not None:
                    st.read_spans.append(res.read_span)
                if canonical.op == "submit":
                    st.submitted_spans = canonical.args["spans"]
                    st.submitted_note = canonical.args.get("note")
                    st.submit_prior_read_spans = prior_read_spans
                    st.submit_prior_explore_calls = prior_explore_calls
                    st.submit_prior_read_calls = prior_read_calls
                    st.submit_prior_grep_returned_hits = prior_grep_returned_hits
                    submitted_this_turn = True
                else:
                    if not res.is_error and not is_dup:
                        if canonical.op != "list_dir":
                            st.explore_calls += 1
                        if canonical.op == "read_file":
                            st.read_calls += 1
                    if canonical.op == "grep" and not res.is_error:
                        out_low = (content or "").strip().lower()
                        if out_low and not out_low.startswith(("no matches", "no files", "error:")):
                            st.grep_returned_hits = True

            msg_by_orig_idx[orig_idx] = {
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": content,
            }

        cap_suffix = f", max {st.max_total_calls} total" if st.max_total_calls is not None else ""
        for orig_idx, (cid, nm) in dropped_by_idx.items():
            msg_by_orig_idx[orig_idx] = {
                "role": "tool",
                "tool_call_id": cid,
                "name": nm,
                "content": f"SKIPPED: exceeded tool-call budget (max {st.max_parallel_calls}/turn{cap_suffix}).",
            }
        tool_messages = [msg_by_orig_idx[i] for i in range(original_len)]

        if submitted_this_turn:
            return self._finalize("submitted", tool_messages=tool_messages)
        if st.turns_used >= st.max_turns:
            return self._finalize("max_turns_reached", tool_messages=tool_messages)
        if st.max_total_calls is not None and st.total_tool_calls >= st.max_total_calls:
            return self._finalize("max_calls_reached", tool_messages=tool_messages)

        if tool_messages:
            tool_messages[-1]["content"] = (tool_messages[-1]["content"] or "") + self._budget_footer(st)

        return StepResult(
            tool_messages=tool_messages,
            done=False,
            reward=None,
            info={"turn": st.turns_used, "total_tool_calls": st.total_tool_calls},
        )

    def _handle_no_tool_calls(self, st: EpisodeState) -> StepResult:
        remaining = st.max_turns - st.turns_used
        if remaining <= 0:
            return self._finalize("no_tool_calls")
        st.nudges_count += 1
        rem_calls = (st.max_total_calls - st.total_tool_calls) if st.max_total_calls is not None else None
        urgent = remaining == 1 or (rem_calls is not None and rem_calls <= 1)
        timeout_txt = "score 0"
        if urgent:
            calls_part = f", {rem_calls} call left" if rem_calls is not None else ""
            urgency = (
                f"FINAL BUDGET ({st.max_turns}/{st.max_turns} turns{calls_part}): "
                f"DO NOT call search/read tools — you MUST call `{st.profile.submit_tool_name}` NOW or {timeout_txt}!"
            )
        else:
            calls_part = f", {rem_calls}/{st.max_total_calls} tool call(s) remaining" if rem_calls is not None else ""
            urgency = f"{remaining} turn(s) remaining{calls_part} (including `{st.profile.submit_tool_name}`)."
        return StepResult(
            tool_messages=[
                {
                    "role": "user",
                    "content": (
                        f"No tool call detected (plain text answers are NOT graded). "
                        f"Invoke `{st.profile.submit_tool_name}` with your spans or a search/read tool. [{urgency}]"
                    ),
                }
            ],
            done=False,
            reward=None,
            info={"turn": st.turns_used, "total_tool_calls": st.total_tool_calls, "nudged": True},
        )

    def _budget_footer(self, st: EpisodeState) -> str:
        remaining_turns = st.max_turns - st.turns_used
        remaining_calls = (st.max_total_calls - st.total_tool_calls) if st.max_total_calls is not None else None
        if remaining_turns == 1 or (remaining_calls is not None and remaining_calls <= 1):
            calls_note = f" ({remaining_calls}/{st.max_total_calls} tool call left)" if remaining_calls is not None else ""
            return format_budget_alert(
                st.profile.submit_tool_name,
                header=f"BUDGET ALERT: Turn {st.turns_used}/{st.max_turns} complete{calls_note} — FINAL SUBMISSION REQUIRED NEXT.",
                stage3=not self.reward_cfg.teacher,
            )
        if remaining_calls is not None and remaining_calls <= st.max_parallel_calls:
            timeout_str = "0 score"
            return (
                "\n\n============================================================\n"
                f"LOW CALL BUDGET: Turn {st.turns_used}/{st.max_turns} complete — ONLY {remaining_calls}/{st.max_total_calls} tool call(s) remaining.\n"
                f"Do NOT emit more than {remaining_calls - 1} search/read call(s); reserve at least 1 call for `{st.profile.submit_tool_name}` "
                f"or the episode terminates immediately with {timeout_str}.\n"
                "============================================================"
            )
        calls_note = f", {remaining_calls}/{st.max_total_calls} tool call(s) remaining" if remaining_calls is not None else ""
        return (
            f"\n\n[Turn {st.turns_used}/{st.max_turns} complete — {remaining_turns} turn(s){calls_note} remaining "
            f"(including `{st.profile.submit_tool_name}` on or before turn {st.max_turns}).]"
        )

    def _finalize(self, reason: str, tool_messages: list[dict[str, Any]] | None = None) -> StepResult:
        assert self.state is not None
        st = self.state
        st.done = True
        eff_read_spans = st.submit_prior_read_spans if st.submit_prior_read_spans is not None else st.read_spans
        eff_explore = st.submit_prior_explore_calls if st.submit_prior_explore_calls is not None else st.explore_calls
        eff_read = st.submit_prior_read_calls if st.submit_prior_read_calls is not None else st.read_calls
        eff_grep_hits = (
            st.submit_prior_grep_returned_hits
            if st.submit_prior_grep_returned_hits is not None
            else st.grep_returned_hits
        )
        reward = compute_reward(
            predicted_spans=st.submitted_spans or [],
            gt_files=st.sample.gt_files,
            gt_spans=st.sample.gt_spans,
            neutral_files=st.sample.neutral_files,
            read_spans=eff_read_spans,
            turns_used=st.turns_used,
            duplicate_calls=st.duplicate_calls,
            malformed_calls=st.malformed_calls,
            cfg=self.reward_cfg,
            did_submit=(st.submitted_spans is not None),
            explore_calls=eff_explore,
            read_calls=eff_read,
            grep_returned_hits=eff_grep_hits,
        )
        st.reward = reward
        return StepResult(
            tool_messages=tool_messages or [],
            done=True,
            reward=reward,
            info={
                "reason": reason,
                "turns_used": st.turns_used,
                "total_tool_calls": st.total_tool_calls,
                "explore_calls": st.explore_calls,
                "read_calls": st.read_calls,
                "effective_explore_calls": eff_explore,
                "effective_read_calls": eff_read,
                "effective_grep_returned_hits": eff_grep_hits,
                "grep_returned_hits": st.grep_returned_hits,
                "max_turns": st.max_turns,
                "max_parallel_calls": st.max_parallel_calls,
                "max_total_calls": st.max_total_calls,
                "submitted_spans_count": len(st.submitted_spans or []),
                "submitted_note": st.submitted_note,
                "harness_profile": st.profile.name,
                "nudges_count": st.nudges_count,
                "checkout_ms": round(st.checkout_ms, 2),
                "tool_ms": round(st.tool_ms, 2),
            },
        )

    def close(self) -> None:
        if self._lease is not None:
            self._lease.release()
            self._lease = None
        self._executor = None

    def __enter__(self) -> MLEgrepEnv:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


_K2_THINK_END_RE = re.compile(r"</ifm\|think(?:_fast(?:er)?)?>")


def _unpack_tool_call(tc: dict[str, Any], idx: int, turn: int) -> tuple[str, str, Any]:
    call_id = str(tc.get("id") or f"call_t{turn}_{idx}")
    if isinstance(tc.get("function"), dict):
        fn = tc["function"]
        return call_id, str(fn.get("name") or ""), fn.get("arguments", "{}")
    return call_id, str(tc.get("name") or ""), tc.get("arguments", {})


def run_openai_rollout(
    env: MLEgrepEnv,
    sample: TrainingSample,
    client: OpenAI,
    model: str,
    temperature: float = 0.2,
    top_p: float | None = None,
    include_transcript: bool = False,
    max_tokens: int | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one complete multi-turn rollout against an OpenAI-compatible chat endpoint (see `mle_grep_env.llm`)."""
    messages, tools = env.reset(sample)
    llm_ms = 0.0

    try:
        last_step: StepResult | None = None
        while True:
            t0 = time.perf_counter()
            msg = chat(
                client,
                model,
                messages,
                tools=tools,
                tool_choice="auto",
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                chat_template_kwargs=chat_template_kwargs or None,
            )
            llm_ms += (time.perf_counter() - t0) * 1000.0
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content")
            # SGLang 0.5.23 K2V3Detector looks for </ifm|think_fast> on effort=medium, whereas
            # K2-Horizon-3.7B closes with </ifm|think>. Strip stray closing tags so multi-turn
            # chat templates do not receive duplicate </ifm|think></ifm|think> in history.
            if isinstance(reasoning, str) and "</ifm|think" in reasoning:
                parts = _K2_THINK_END_RE.split(reasoning, maxsplit=1)
                reasoning = parts[0]
                if not content and len(parts) > 1 and parts[1]:
                    content = parts[1]
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning is not None:
                assistant_msg["reasoning_content"] = reasoning
            elif chat_template_kwargs and "reasoning_effort" in chat_template_kwargs:
                # K2-Horizon's Jinja template requires an explicit string thinking field on every assistant turn.
                assistant_msg["reasoning_content"] = ""
            tool_calls = msg.get("tool_calls") or []
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)

            last_step = env.step(tool_calls)
            messages.extend(last_step.tool_messages)
            if last_step.done:
                break

        assert last_step is not None and last_step.reward is not None
        info = {**last_step.info, "llm_ms": round(llm_ms, 2)}
        out: dict[str, Any] = {
            "task_id": sample.task_id,
            "repo": sample.repo,
            "language": sample.language,
            "harness_profile": sample.harness_profile,
            "query_source_col": sample.query_source_col,
            "hint_type": sample.hint_type,
            "info": info,
            "reward": last_step.reward.to_dict(),
            "submitted_spans": env.state.submitted_spans if env.state else [],
            "gt_files": sample.gt_files,
        }
        if include_transcript:
            out.update(
                model=model,
                base_commit=sample.base_commit,
                system_prompt_variant=sample.system_prompt_variant,
                gt_spans=sample.gt_spans,
                tools=tools,
                transcript=messages,
            )
        return out
    finally:
        env.close()

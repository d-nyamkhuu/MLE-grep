"""veRL 0.9 AgentLoop that runs MLE-grep episodes through `MLEgrepEnv`.

Why a dedicated `MLEgrepAgentLoop` instead of the generic `ToolAgentLoop`:
1. **Model-agnostic parsing:** tool calls and reasoning are parsed by SGLang's own parsers
   (`tool_call_parser` / `reasoning_parser` in the `mle_grep:` config section), the same code `sglang serve` runs at eval.
2. **Persistent per-trajectory `/dev/shm` session:** one `MLEgrepEnv` per trajectory (released in `finally`)
   tracks prior-turn `read_spans`, duplicate and malformed calls, turns used, and budget alerts.
3. **Sole turn-limit enforcement and immediate termination on `submit`:** Turn-N and final-token `submit`
   calls are always graded instead of being dropped by `ToolAgentLoop`.
4. **Per-sample harness schemas:** each sample renders and parses with its own harness tool schema
   without mutating the shared `self.tool_schemas`.
"""

from __future__ import annotations

import asyncio
import logging
import types
from pathlib import Path
from typing import Any

from mle_grep_env.dataloader import TrainingSample
from mle_grep_env.env import MLEgrepEnv
from mle_grep_env.integrations.sglang_parsing import parse_tool_calls
from mle_grep_env.integrations.verl_adapter import get_shared_pool
from mle_grep_env.reward import RewardConfig
from mle_grep_env.utils import format_budget_alert

logger = logging.getLogger(__name__)


def build_verl_reward_extra(bd: Any, st: Any, assistant_turns: int) -> dict[str, float]:
    """Build per-episode veRL training metrics from terminal `(RewardBreakdown, EpisodeState)`."""
    submitted = st.submitted_spans is not None
    turns_used = max(1, int(assistant_turns))
    total_calls = int(st.total_tool_calls)
    eff_explore = int(st.submit_prior_explore_calls if st.submit_prior_explore_calls is not None else st.explore_calls)
    eff_read = int(st.submit_prior_read_calls if st.submit_prior_read_calls is not None else st.read_calls)

    return {
        "span_score": float(bd.span_score),
        "f1_file": float(bd.f1_file),
        "file_precision": float(bd.file_precision),
        "file_recall": float(bd.file_recall),
        "f1_span_hit": float(bd.f1_span_hit),
        "span_hit_recall": float(bd.span_hit_recall),
        "f1_line": float(bd.f1_line),
        "line_precision": float(bd.line_precision),
        "gt_spans_read": float(bd.gt_spans_read_ratio),
        "gt_spans_read_submitted": float(bd.gt_spans_read_submitted_ratio),
        "submitted": float(submitted),
        "turns_used": float(turns_used),
        "total_tool_calls": float(total_calls),
        "effective_explore_calls": float(eff_explore),
        "effective_read_calls": float(eff_read),
        "calls_per_turn": float(total_calls) / float(turns_used),
        "malformed_calls": float(st.malformed_calls),
        "duplicate_calls": float(st.duplicate_calls),
        "is_unanswerable": float(bd.is_unanswerable),
        "abstained": float(bd.abstained),
        "one_call_quit": float(bd.abstained and eff_explore == 1),
        "one_turn_quit": float(bd.abstained and turns_used <= 2),
        "zero_call_quit": float(bd.abstained and eff_explore == 0),
        "fp_files": float(bd.fp_files),
        "unread_submitted_files": float(bd.unread_submitted_files),
    }


try:
    from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput
    from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
    from verl.experimental.agent_loop.tool_parser import FunctionCall, ToolParser
    from verl.utils.profiler import simple_timer

    _HAS_VERL = True
except Exception:  # pragma: no cover - CPU unit test environments without veRL
    _HAS_VERL = False


if _HAS_VERL:

    @ToolParser.register("sglang")
    class SGLangToolParser(ToolParser):
        """verl `ToolParser` backed by SGLang's reasoning and tool-call parsers (see `sglang_parsing`)."""

        def __init__(
            self,
            tokenizer: Any,
            tool_call_parser: str | None = None,
            reasoning_parser: str | None = None,
            stop_tokens: list[str] | tuple[str, ...] = (),
            chat_template_kwargs: dict[str, Any] | None = None,
        ) -> None:
            super().__init__(tokenizer)
            self.tool_call_parser = tool_call_parser
            self.reasoning_parser = reasoning_parser
            self.chat_template_kwargs = dict(chat_template_kwargs or {})
            ids = [tokenizer.convert_tokens_to_ids(t) for t in stop_tokens]
            eos = getattr(tokenizer, "eos_token_id", None)
            self._stop_ids = sorted({i for i in [*ids, eos] if isinstance(i, int) and i >= 0})

        @property
        def stop_token_ids(self) -> list[int]:
            return self._stop_ids

        async def extract_tool_calls(self, responses_ids: list[int], tools: Any = None) -> tuple[str, list[FunctionCall]]:
            if not self.tool_call_parser:
                raise ValueError("SGLangToolParser needs `tool_call_parser`; set mle_grep.tool_call_parser in the training config.")
            loop = asyncio.get_running_loop()
            text = await loop.run_in_executor(None, lambda: self.tokenizer.decode(responses_ids, skip_special_tokens=False))
            if self.tokenizer.pad_token:
                text = text.replace(self.tokenizer.pad_token, "")
            content, calls = parse_tool_calls(
                text,
                tools,
                tool_call_parser=self.tool_call_parser,
                reasoning_parser=self.reasoning_parser,
                chat_template_kwargs=self.chat_template_kwargs,
            )
            return content, [FunctionCall(name=name, arguments=args) for name, args in calls]

    _EPISODE_SEMAPHORES: dict[int, asyncio.Semaphore] = {}

    def _get_episode_semaphore(limit: int) -> asyncio.Semaphore | None:
        if limit <= 0:
            return None
        loop_id = id(asyncio.get_running_loop())
        sem = _EPISODE_SEMAPHORES.get(loop_id)
        if sem is None:
            sem = asyncio.Semaphore(limit)
            _EPISODE_SEMAPHORES[loop_id] = sem
        return sem

    class MLEgrepAgentLoop(ToolAgentLoop):
        """Stateful multi-turn veRL AgentLoop backed directly by `MLEgrepEnv` + `/dev/shm` CheckoutPool."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            # Let `MLEgrepEnv` be the sole turn-limit enforcer so Turn-N `submit` calls are ALWAYS graded.
            self._default_max_turns = int(self.max_assistant_turns or 15)
            self.max_assistant_turns = max(self._default_max_turns + 1, 32)
            env_cfg = self.config.get("mle_grep") or {}  # `mle_grep:` section of the training config
            self.tool_parser = SGLangToolParser(
                self.tokenizer,
                tool_call_parser=env_cfg.get("tool_call_parser"),
                reasoning_parser=env_cfg.get("reasoning_parser"),
                stop_tokens=list(env_cfg.get("stop_tokens") or ()),
                chat_template_kwargs=dict(getattr(self, "apply_chat_template_kwargs", {}) or {}),
            )
            self.max_turn_tokens = int(env_cfg.get("max_turn_tokens", 3072))
            self.context_alert_buffer_tokens = int(env_cfg.get("context_alert_tokens", 6000))
            self.max_concurrent_episodes = int(env_cfg.get("max_concurrent_episodes_per_worker", 0))
            self.reward_cfg = RewardConfig.from_preset(str(env_cfg.get("reward_preset", "stage3_dense")))
            logger.info("MLEgrepAgentLoop RewardConfig: %s", self.reward_cfg)
            self._pool = get_shared_pool(
                repos_dir=Path(env_cfg.get("repos_dir", "data/repos")),
                mount_dir=str(env_cfg.get("checkout_dir", "/dev/shm/mle_grep_pool")),
                max_entries=int(env_cfg.get("max_checkouts", 128)),
            )

        def _build_sample(self, kwargs: dict[str, Any]) -> TrainingSample:
            return TrainingSample.from_verl_row(
                kwargs,
                default_max_turns=self._default_max_turns or 15,
                default_max_parallel_calls=int(self.max_parallel_calls or 8),
            )

        async def run(self, sampling_params: dict[str, Any], priority: int = 0, **kwargs: Any) -> AgentLoopOutput:
            sem = _get_episode_semaphore(self.max_concurrent_episodes)
            if sem is None:
                return await self._run_episode(sampling_params, priority=priority, **kwargs)
            async with sem:
                return await self._run_episode(sampling_params, priority=priority, **kwargs)

        async def _run_episode(
            self, sampling_params: dict[str, Any], priority: int = 0, **kwargs: Any
        ) -> AgentLoopOutput:
            messages = list(kwargs["raw_prompt"])
            sample = self._build_sample(kwargs)
            env = MLEgrepEnv(
                pool=self._pool,
                max_turns=sample.max_turns or 15,
                max_parallel_calls=sample.max_parallel_calls or 8,
                max_total_calls=sample.max_total_calls,
                reward_cfg=self.reward_cfg,
            )
            loop = asyncio.get_running_loop()
            reset_messages, active_schemas = await loop.run_in_executor(None, env.reset, sample)
            # Keep the system prompt in sync with the active reward mode & tool schema.
            if reset_messages and reset_messages[0].get("role") == "system":
                if messages and messages[0].get("role") == "system":
                    messages[0] = dict(reset_messages[0])
                else:
                    messages.insert(0, dict(reset_messages[0]))

            agent_data = AgentData(
                messages=messages,
                image_data=None,
                video_data=None,
                audio_data=None,
                mm_processor_kwargs=None,
                metrics={},
                request_id=self._make_request_id(priority, self.rollout_config.full_determinism),
                tools_kwargs={},
            )
            agent_data._active_tool_schemas = active_schemas  # type: ignore[attr-defined]
            # verl hands `_active_tools[*].tool_schema` to the tool parser; SGLang types arguments by these schemas.
            agent_data._active_tools = {  # type: ignore[attr-defined]
                s["function"]["name"]: types.SimpleNamespace(tool_schema=s) for s in active_schemas
            }
            agent_data._mle_env = env  # type: ignore[attr-defined]
            agent_data._mle_last_reward = None  # type: ignore[attr-defined]

            try:
                state = AgentState.PENDING
                while state != AgentState.TERMINATED:
                    if state == AgentState.PENDING:
                        state = await self._handle_pending_state(agent_data, sampling_params)
                    elif state == AgentState.GENERATING:
                        state = await self._handle_generating_state(agent_data, sampling_params)
                    elif state == AgentState.PROCESSING_TOOLS:
                        state = await self._handle_processing_tools_state(agent_data)
                    else:
                        state = AgentState.TERMINATED

                bd = getattr(agent_data, "_mle_last_reward", None) or env._finalize("terminated").reward
                assert bd is not None and env.state is not None
                reward_extra = build_verl_reward_extra(bd, env.state, agent_data.assistant_turns)
            finally:
                env.close()

            n_resp = len(agent_data.response_mask)
            response_ids = agent_data.prompt_ids[-n_resp:] if n_resp > 0 else []
            prompt_ids = agent_data.prompt_ids[: len(agent_data.prompt_ids) - n_resp]
            if not response_ids:
                response_ids = [self.tokenizer.eos_token_id or 1]
                agent_data.response_mask = [1]

            return AgentLoopOutput(
                prompt_ids=prompt_ids,
                response_ids=response_ids[: self.response_length],
                response_mask=agent_data.response_mask[: self.response_length],
                multi_modal_data={},
                mm_processor_kwargs=agent_data.mm_processor_kwargs,
                mm_processor_output=agent_data.mm_processor_output,
                response_logprobs=(
                    agent_data.response_logprobs[: self.response_length] if agent_data.response_logprobs else None
                ),
                reward_score=float(bd.total_reward),
                num_turns=agent_data.user_turns + agent_data.assistant_turns + 1,
                metrics=AgentLoopMetrics(**agent_data.metrics),
                routed_experts=(
                    agent_data.routed_experts[: len(prompt_ids) + self.response_length]
                    if agent_data.routed_experts is not None
                    else None
                ),
                extra_fields={
                    **agent_data.extra_fields,
                    "turn_scores": agent_data.turn_scores,
                    "tool_rewards": agent_data.tool_rewards,
                    "reward_extra_info": reward_extra,
                },
            )

        async def _handle_pending_state(
            self, agent_data: AgentData, sampling_params: dict[str, Any]
        ) -> AgentState:
            """Render Turn-1 `prompt_ids` with per-sample `_active_tool_schemas` (safe across workers)."""
            schemas = getattr(agent_data, "_active_tool_schemas", self.tool_schemas)
            if hasattr(self, "apply_chat_template"):
                raw_ids = await self.apply_chat_template(
                    agent_data.messages, tools=schemas, images=agent_data.image_data, videos=agent_data.video_data
                )
            else:
                loop = asyncio.get_running_loop()
                ct_kwargs = dict(getattr(self, "apply_chat_template_kwargs", {}) or {})
                raw_ids = await loop.run_in_executor(
                    None,
                    lambda: self.tokenizer.apply_chat_template(
                        agent_data.messages, tools=schemas, add_generation_prompt=True, tokenize=True, **ct_kwargs
                    ),
                )
            if isinstance(raw_ids, dict) or hasattr(raw_ids, "get"):
                raw_ids = raw_ids["input_ids"]
            elif isinstance(raw_ids, tuple) and raw_ids:
                raw_ids = raw_ids[0]
            ids_list = raw_ids.tolist() if hasattr(raw_ids, "tolist") else list(raw_ids)
            if ids_list and isinstance(ids_list[0], (list, tuple)):
                ids_list = list(ids_list[0])
            agent_data.prompt_ids = [int(t) for t in ids_list]
            return AgentState.GENERATING

        async def _handle_generating_state(
            self, agent_data: AgentData, sampling_params: dict[str, Any], ignore_termination: bool = False
        ) -> AgentState:
            """Cap per-turn tokens while preserving final-turn/final-token `submit` grading."""
            turn_cap = min(self.max_turn_tokens, max(128, self.response_length - len(agent_data.response_mask)))
            return await super()._handle_generating_state(
                agent_data, {**sampling_params, "max_new_tokens": turn_cap}, ignore_termination=True
            )

        async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
            """Execute parsed parallel tool calls through `MLEgrepEnv` and stop immediately if done."""
            env: MLEgrepEnv = agent_data._mle_env  # type: ignore[attr-defined]
            previous_messages = list(agent_data.messages)
            openai_calls = [
                {
                    "id": tc.tool_call_id or f"call_{agent_data.assistant_turns}_{idx}",
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for idx, tc in enumerate(agent_data.tool_calls)
            ]

            loop = asyncio.get_running_loop()
            with simple_timer("tool_calls", agent_data.metrics):
                step_res = await loop.run_in_executor(None, env.step, openai_calls)

            if step_res.reward is not None:
                agent_data._mle_last_reward = step_res.reward  # type: ignore[attr-defined]
            if step_res.done or len(agent_data.response_mask) >= self.response_length:
                return AgentState.TERMINATED

            add_messages: list[dict[str, Any]] = []
            for idx, m in enumerate(step_res.tool_messages):
                text = str(m.get("content") or "")
                if len(text) > self.max_tool_response_length:
                    head = int(self.max_tool_response_length * 0.8)
                    tail = max(0, self.max_tool_response_length - head)
                    text = text[:head] + "\n...(truncated)...\n" + (text[-tail:] if tail > 0 else "")
                tmsg: dict[str, Any] = {"role": "tool", "content": text}
                if m.get("name"):
                    tmsg["name"] = m["name"]
                elif idx < len(agent_data.tool_calls):
                    tmsg["name"] = agent_data.tool_calls[idx].name
                if m.get("tool_call_id"):
                    tmsg["tool_call_id"] = m["tool_call_id"]
                add_messages.append(tmsg)

            if add_messages and env.state is not None:
                est_tool_tokens = sum(len(str(m.get("content") or "")) for m in add_messages) // 3
                if (
                    len(agent_data.response_mask) + est_tool_tokens
                    >= self.response_length - self.context_alert_buffer_tokens
                    and "BUDGET ALERT" not in str(add_messages[-1].get("content") or "")
                ):
                    add_messages[-1]["content"] = str(add_messages[-1].get("content") or "") + format_budget_alert(
                        env.state.profile.submit_tool_name,
                        header="CONTEXT BUDGET ALERT: Running low on token budget — FINAL SUBMISSION REQUIRED NEXT.",
                        stage3=not self.reward_cfg.teacher,
                    )

            agent_data.messages.extend(add_messages)
            schemas = getattr(agent_data, "_active_tool_schemas", self.tool_schemas)
            merge_result, response_mask, response_logprobs = await self.ct_merge_context_msg(
                previous_messages,
                agent_data.messages,
                agent_data.prompt_ids,
                agent_data.response_mask,
                agent_data.response_logprobs if agent_data.response_logprobs else None,
                tools=schemas,
            )
            if len(response_mask) >= self.response_length:
                return AgentState.TERMINATED
            agent_data.prompt_ids = merge_result.token_ids
            agent_data.response_mask = response_mask
            if agent_data.response_logprobs:
                agent_data.response_logprobs = response_logprobs or []
            agent_data.user_turns += 1
            return AgentState.GENERATING

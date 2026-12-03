"""Model output parsing via SGLang's built-in reasoning and tool-call parsers.

Training rollouts use the same parsers as `sglang serve --reasoning-parser <name> --tool-call-parser <name>`,
so a model is supported here whenever SGLang supports it: pick the two parser names from SGLang's docs.
"""

from __future__ import annotations

import os
import types
from collections.abc import Mapping, Sequence
from typing import Any

# SGLang drops calls to tools missing from the schema by default. Forward them instead so `MLEgrepEnv`
# can answer with an "unknown tool" error and count the call as malformed, as it does for every harness.
os.environ.setdefault("SGLANG_FORWARD_UNKNOWN_TOOLS", "1")


def _to_sglang_tools(tools: Sequence[Any] | None) -> list[Any]:
    from sglang.srt.entrypoints.openai.protocol import Tool

    out = []
    for t in tools or ():
        payload = t.model_dump(exclude_none=True) if hasattr(t, "model_dump") else dict(t)
        out.append(Tool.model_validate(payload))
    return out


def parse_tool_calls(
    text: str,
    tools: Sequence[Any] | None,
    *,
    tool_call_parser: str,
    reasoning_parser: str | None = None,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> tuple[str, list[tuple[str, str]]]:
    """Split one assistant turn into `(content, [(tool_name, arguments_json), ...])`.

    Tool calls are only searched for after the reasoning block, so calls quoted mid-thought never execute.
    `content` keeps the raw reasoning text and drops the tool-call markup.
    """
    from sglang.srt.function_call.function_call_parser import FunctionCallParser
    from sglang.srt.parser.reasoning_parser import ReasoningParser

    prefix, body = "", text
    if reasoning_parser:
        ct_kwargs = dict(chat_template_kwargs or {})
        request = types.SimpleNamespace(chat_template_kwargs=ct_kwargs, reasoning_effort=ct_kwargs.get("reasoning_effort"))
        _, normal = ReasoningParser(model_type=reasoning_parser, stream_reasoning=False, request=request).parse_non_stream(text)
        body = normal or ""
        cut = text.rfind(body) if body else -1
        prefix = text[:cut] if cut >= 0 else ("" if body else text)

    if not body:
        return prefix, []
    rest, items = FunctionCallParser(tools=_to_sglang_tools(tools), tool_call_parser=tool_call_parser).parse_non_stream(body)
    return prefix + (rest or ""), [(item.name, item.parameters) for item in items]

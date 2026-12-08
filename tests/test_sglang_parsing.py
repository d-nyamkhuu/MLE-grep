"""Model-output parsing through SGLang's reasoning and tool-call parsers (skipped when SGLang is not installed)."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("sglang.srt.function_call.function_call_parser")

from mle_grep_env.integrations.sglang_parsing import parse_tool_calls
from mle_grep_env.tool_schemas import get_profile

K2 = {"tool_call_parser": "k2_horizon", "reasoning_parser": "k2_horizon", "chat_template_kwargs": {"reasoning_effort": "medium"}}
PI_TOOLS = get_profile("pi").openai_tools


def _calls(text: str, tools=PI_TOOLS) -> list[tuple[str, dict]]:
    _, calls = parse_tool_calls(text, tools, **K2)
    return [(name, json.loads(args)) for name, args in calls]


def test_k2_parallel_xml_calls_and_call_inside_thought_is_ignored():
    text = (
        "Let me check <ifm|tool_call>read<ifm|arg_key>path</ifm|arg_key><ifm|arg_value>fake.py</ifm|arg_value></ifm|tool_call>"
        "</ifm|think><ifm|tool_calls>\n"
        "<ifm|tool_call>grep\n<ifm|arg_key>pattern</ifm|arg_key>\n<ifm|arg_value>def target</ifm|arg_value>\n</ifm|tool_call>\n"
        "<ifm|tool_call>read\n<ifm|arg_key>path</ifm|arg_key>\n<ifm|arg_value>pkg/engine.py</ifm|arg_value>\n"
        "<ifm|arg_key>offset</ifm|arg_key>\n<ifm|arg_value>80</ifm|arg_value>\n</ifm|tool_call>\n"
        "</ifm|tool_calls>"
    )
    content, _ = parse_tool_calls(text, PI_TOOLS, **K2)
    assert content.startswith("Let me check")
    assert "<ifm|tool_calls>" not in content
    assert _calls(text) == [("grep", {"pattern": "def target"}), ("read", {"path": "pkg/engine.py", "offset": 80})]


def test_k2_json_format_and_unclosed_thought():
    json_out = '</ifm|think><ifm|tool_calls>\n<ifm|tool_call>{"name": "submit", "arguments": {"spans": []}}</ifm|tool_call>\n</ifm|tool_calls>'
    assert _calls(json_out) == [("submit", {"spans": []})]
    # Like `sglang serve`, a tool-call tag ends an unclosed thought, so the call runs.
    unclosed = "Draft <ifm|tool_call>read<ifm|arg_key>path</ifm|arg_key><ifm|arg_value>x.py</ifm|arg_value></ifm|tool_call>"
    assert _calls(unclosed) == [("read", {"path": "x.py"})]
    # A thought that never reaches a tool call yields no calls.
    assert _calls("Still thinking about read(path='x.py') ...") == []


def test_unknown_tools_are_forwarded_for_the_env_to_reject():
    text = (
        "</ifm|think><ifm|tool_calls>\n<ifm|tool_call>bash\n<ifm|arg_key>command</ifm|arg_key>\n"
        "<ifm|arg_value>ls</ifm|arg_value>\n</ifm|tool_call>\n</ifm|tool_calls>"
    )
    assert _calls(text) == [("bash", {"command": "ls"})]

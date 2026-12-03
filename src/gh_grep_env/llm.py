"""OpenAI-compatible chat client shared by the data, rollout and evaluation scripts.

The endpoint and key come from the standard `OPENAI_BASE_URL` / `OPENAI_API_KEY` environment variables, or from
`base_url` / `api_key` arguments, so any OpenAI-compatible server works: the OpenAI API, `sglang serve`, vLLM, etc.
The `openai` SDK retries rate limits (429), timeouts, connection errors and 5xx responses with exponential backoff
and honours `Retry-After`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletion

DEFAULT_MAX_RETRIES = 8
# Sampling parameters some servers accept that are not part of the OpenAI request schema.
_EXTRA_BODY_KEYS = ("chat_template_kwargs", "top_k", "min_p", "repetition_penalty")


def _client_kwargs(base_url: str | None, api_key: str | None, timeout: float, max_retries: int) -> dict[str, Any]:
    # Local servers (sglang, vLLM) need no key, but the SDK requires one to be set.
    key = api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
    return {"base_url": base_url, "api_key": key, "timeout": timeout, "max_retries": max_retries}


def make_client(
    base_url: str | None = None,
    api_key: str | None = None,
    *,
    timeout: float = 120.0,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> OpenAI:
    return OpenAI(**_client_kwargs(base_url, api_key, timeout, max_retries))


def make_async_client(
    base_url: str | None = None,
    api_key: str | None = None,
    *,
    timeout: float = 120.0,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> AsyncOpenAI:
    return AsyncOpenAI(**_client_kwargs(base_url, api_key, timeout, max_retries))


def _request(model: str, messages: Sequence[Mapping[str, Any]], params: Mapping[str, Any]) -> dict[str, Any]:
    req = {k: v for k, v in params.items() if v is not None}
    extra = {k: req.pop(k) for k in _EXTRA_BODY_KEYS if k in req}
    if extra:
        req["extra_body"] = extra
    return {"model": model, "messages": [dict(m) for m in messages], **req}


def complete(client: OpenAI, model: str, messages: Sequence[Mapping[str, Any]], **params: Any) -> ChatCompletion:
    """One chat completion. `None` parameters are not sent; `chat_template_kwargs`, `top_k`, ... go in the body as-is."""
    return client.chat.completions.create(**_request(model, messages, params))


def chat(client: OpenAI, model: str, messages: Sequence[Mapping[str, Any]], **params: Any) -> dict[str, Any]:
    """`complete`, returning the assistant message as a dict that keeps server-specific fields such as
    `reasoning_content`."""
    return complete(client, model, messages, **params).choices[0].message.model_dump(exclude_none=True)


async def achat(client: AsyncOpenAI, model: str, messages: Sequence[Mapping[str, Any]], **params: Any) -> dict[str, Any]:
    """Async `chat`."""
    resp = await client.chat.completions.create(**_request(model, messages, params))
    return resp.choices[0].message.model_dump(exclude_none=True)

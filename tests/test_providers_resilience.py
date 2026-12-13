"""Tests for circuit breaker, transient HTTP retries, and provider adapters."""

from __future__ import annotations

import json

import httpx
import pytest

from forge_agent.core.models import LLMMessage, ToolCall
from forge_agent.providers.anthropic_provider import AnthropicProvider
from forge_agent.providers.base import (
    CircuitBreaker,
    CircuitOpenError,
    ProviderTransientError,
    with_provider_resilience,
)
from forge_agent.providers.openai_compat import OpenAICompatProvider


@pytest.mark.asyncio
async def test_circuit_breaker_opens_and_recovers() -> None:
    breaker = CircuitBreaker(failure_threshold=2, cooldown_sec=60.0)

    async def _fail() -> None:  # type: ignore[return]
        raise ProviderTransientError("429")

    for _ in range(2):
        with pytest.raises(ProviderTransientError):
            await with_provider_resilience(_fail, breaker=breaker, attempts=1)

    assert await breaker.allow_request() is False
    with pytest.raises(CircuitOpenError):
        await with_provider_resilience(_fail, breaker=breaker, attempts=1)

    await breaker.record_success()
    assert await breaker.allow_request() is True


@pytest.mark.asyncio
async def test_openai_provider_retries_429_and_parses_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, text="rate limit")
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "Checking code.",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "search_code",
                                        "arguments": json.dumps({"query": "pagination"}),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 30,
                    "prompt_tokens_details": {"cached_tokens": 20},
                },
            },
        )

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: orig_client(transport=transport, **kwargs),
    )

    provider = OpenAICompatProvider(api_key="test-key", model="gpt-4o-mini")
    resp = await provider.complete([LLMMessage(role="user", content="fix bug")])
    assert attempts == 2
    assert resp.tool_calls[0].name == "search_code"
    assert resp.tool_calls[0].arguments["query"] == "pagination"
    assert resp.usage.cached_tokens == 20


@pytest.mark.asyncio
async def test_anthropic_provider_parses_tool_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["system"] == "sys prompt"
        return httpx.Response(
            200,
            json={
                "model": "claude-3-7-sonnet-latest",
                "stop_reason": "tool_use",
                "content": [
                    {"type": "text", "text": "Reading file."},
                    {
                        "type": "tool_use",
                        "id": "tu_1",
                        "name": "read_file_range",
                        "input": {"path": "pkg/app.py", "start_line": 1, "end_line": 20},
                    },
                ],
                "usage": {"input_tokens": 80, "output_tokens": 25, "cache_read_input_tokens": 10},
            },
        )

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: orig_client(transport=transport, **kwargs),
    )

    provider = AnthropicProvider(api_key="test-key")
    resp = await provider.complete(
        [
            LLMMessage(role="system", content="sys prompt"),
            LLMMessage(role="user", content="inspect"),
        ]
    )
    assert resp.tool_calls[0].name == "read_file_range"
    assert resp.usage.prompt_tokens == 80
    assert resp.usage.cached_tokens == 10


def test_openai_compat_preserves_extra_content_thought_signature() -> None:
    provider = OpenAICompatProvider(api_key="test-key", model="gemini-3.5-flash-lite")
    msgs = [
        LLMMessage(
            role="assistant",
            content="",
            tool_calls=[
                ToolCall(
                    id="call_g1",
                    name="search_code",
                    arguments={"query": "lru"},
                    extra_content={"google": {"thought_signature": "sig_abc123"}},
                )
            ],
        )
    ]
    serialized = provider._serialize_messages(msgs)
    assert serialized[0]["tool_calls"][0]["extra_content"] == {
        "google": {"thought_signature": "sig_abc123"}
    }

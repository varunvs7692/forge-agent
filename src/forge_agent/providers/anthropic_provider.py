"""Anthropic Messages API provider adapter with native tool-use normalization."""

from __future__ import annotations

import time
from typing import Any

import httpx

from forge_agent.core.models import LLMMessage, LLMResponse, TokenUsage, ToolCall
from forge_agent.providers.base import (
    CircuitBreaker,
    ProviderFatalError,
    ProviderTransientError,
    with_provider_resilience,
)


class AnthropicProvider:
    """Async adapter for Anthropic `/v1/messages` with tool calling."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-3-7-sonnet-latest",
        base_url: str = "https://api.anthropic.com/v1",
        timeout_sec: float = 60.0,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.breaker = breaker or CircuitBreaker()

    def _split_messages(
        self, messages: list[LLMMessage]
    ) -> tuple[str, list[dict[str, Any]]]:
        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "system":
                system_parts.append(msg.content)
                continue
            if msg.role == "tool":
                converted.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": msg.tool_call_id or "tool_0",
                                "content": msg.content,
                            }
                        ],
                    }
                )
                continue
            if msg.role == "assistant" and msg.tool_calls:
                blocks: list[dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                converted.append({"role": "assistant", "content": blocks})
                continue
            converted.append({"role": msg.role, "content": msg.content})
        return "\n\n".join(system_parts), converted

    def _convert_tools(self, tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        if not tools:
            return []
        result: list[dict[str, Any]] = []
        for tool in tools:
            fn = tool.get("function", tool)
            result.append(
                {
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
                }
            )
        return result

    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        stage: str = "agent",
    ) -> LLMResponse:
        """Invoke Anthropic Messages API with retry and circuit-breaker handling."""
        del stage
        system_prompt, anthropic_msgs = self._split_messages(messages)
        body: dict[str, Any] = {
            "model": self.model,
            "messages": anthropic_msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if system_prompt:
            body["system"] = system_prompt
        converted_tools = self._convert_tools(tools)
        if converted_tools:
            body["tools"] = converted_tools

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }

        async def _send() -> LLMResponse:
            start = time.perf_counter()
            try:
                async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
                    resp = await client.post(
                        f"{self.base_url}/messages",
                        headers=headers,
                        json=body,
                    )
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                raise ProviderTransientError(f"Network error calling Anthropic: {exc}") from exc

            if resp.status_code in {408, 409, 429, 500, 502, 503, 504, 529}:
                raise ProviderTransientError(
                    f"Transient HTTP {resp.status_code}: {resp.text[:300]}"
                )
            if resp.status_code >= 400:
                raise ProviderFatalError(f"Fatal HTTP {resp.status_code}: {resp.text[:300]}")

            data = resp.json()
            text_parts: list[str] = []
            tool_calls: list[ToolCall] = []
            for block in data.get("content", []):
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
                elif block.get("type") == "tool_use":
                    tool_calls.append(
                        ToolCall(
                            id=block.get("id", f"tool_{len(tool_calls)}"),
                            name=block.get("name", ""),
                            arguments=block.get("input", {}),
                        )
                    )

            usage_raw = data.get("usage", {})
            usage = TokenUsage(
                prompt_tokens=int(usage_raw.get("input_tokens", 0)),
                completion_tokens=int(usage_raw.get("output_tokens", 0)),
                cached_tokens=int(usage_raw.get("cache_read_input_tokens", 0)),
            )
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return LLMResponse(
                content="\n".join(text_parts),
                tool_calls=tool_calls,
                usage=usage,
                model=data.get("model", self.model),
                latency_ms=latency_ms,
                finish_reason=data.get("stop_reason", "stop") or "stop",
            )

        return await with_provider_resilience(_send, breaker=self.breaker)

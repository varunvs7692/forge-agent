"""OpenAI-compatible chat completions provider (OpenAI, Gemini compat, Ollama, vLLM)."""

from __future__ import annotations

import json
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


class OpenAICompatProvider:
    """Async adapter for OpenAI-compatible `/chat/completions` endpoints."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout_sec: float = 60.0,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.breaker = breaker or CircuitBreaker()

    def _serialize_messages(self, messages: list[LLMMessage]) -> list[dict[str, Any]]:
        payload: list[dict[str, Any]] = []
        for msg in messages:
            entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.tool_calls:
                serialized_tcs: list[dict[str, Any]] = []
                for tc in msg.tool_calls:
                    item: dict[str, Any] = {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    if tc.extra_content is not None:
                        item["extra_content"] = tc.extra_content
                    serialized_tcs.append(item)
                entry["tool_calls"] = serialized_tcs
            if msg.tool_call_id:
                entry["tool_call_id"] = msg.tool_call_id
            if msg.name:
                entry["name"] = msg.name
            payload.append(entry)
        return payload

    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        stage: str = "agent",
    ) -> LLMResponse:
        """Send a chat completion request with retry and circuit-breaker handling."""
        del stage  # Stage metadata used by ReplayCodingProvider / telemetry wrappers
        body: dict[str, Any] = {
            "model": self.model,
            "messages": self._serialize_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        async def _send() -> LLMResponse:
            start = time.perf_counter()
            try:
                async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
                    resp = await client.post(
                        f"{self.base_url}/chat/completions",
                        headers=headers,
                        json=body,
                    )
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                raise ProviderTransientError(f"Network error calling OpenAI API: {exc}") from exc

            if resp.status_code in {408, 409, 429, 500, 502, 503, 504}:
                raise ProviderTransientError(
                    f"Transient HTTP {resp.status_code}: {resp.text[:300]}"
                )
            if resp.status_code >= 400:
                raise ProviderFatalError(f"Fatal HTTP {resp.status_code}: {resp.text[:300]}")

            data = resp.json()
            choice = data["choices"][0]
            message = choice["message"]
            raw_tool_calls = message.get("tool_calls") or []
            parsed_calls: list[ToolCall] = []
            for tc in raw_tool_calls:
                fn = tc.get("function", {})
                raw_args = fn.get("arguments", "{}")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    args = {"_raw": raw_args}
                raw_extra = tc.get("extra_content")
                parsed_calls.append(
                    ToolCall(
                        id=tc.get("id", f"call_{len(parsed_calls)}"),
                        name=fn.get("name", ""),
                        arguments=args if isinstance(args, dict) else {"value": args},
                        extra_content=raw_extra if isinstance(raw_extra, dict) else None,
                    )
                )

            usage_raw = data.get("usage", {})
            cached = (
                usage_raw.get("prompt_tokens_details", {}).get("cached_tokens", 0)
                if isinstance(usage_raw.get("prompt_tokens_details"), dict)
                else 0
            )
            usage = TokenUsage(
                prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
                completion_tokens=int(usage_raw.get("completion_tokens", 0)),
                cached_tokens=int(cached),
            )
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return LLMResponse(
                content=message.get("content") or "",
                tool_calls=parsed_calls,
                usage=usage,
                model=data.get("model", self.model),
                latency_ms=latency_ms,
                finish_reason=choice.get("finish_reason", "stop") or "stop",
            )

        return await with_provider_resilience(_send, breaker=self.breaker)

"""Base protocol, resilience primitives, and circuit breaker for LLM providers."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any, Protocol, runtime_checkable

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from forge_agent.core.models import LLMMessage, LLMResponse


class ProviderTransientError(RuntimeError):
    """Retryable upstream error (rate limit, timeout, 5xx)."""


class ProviderFatalError(RuntimeError):
    """Non-retryable upstream error (auth failure, bad schema, invalid model)."""


class CircuitOpenError(RuntimeError):
    """Raised when circuit breaker prevents calling an unhealthy provider."""


class CircuitBreaker:
    """Sliding-threshold circuit breaker protecting batch eval runs from cascading outages."""

    def __init__(self, failure_threshold: int = 5, cooldown_sec: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_sec = cooldown_sec
        self._failures = 0
        self._opened_at: float | None = None
        self._lock = asyncio.Lock()

    async def allow_request(self) -> bool:
        """Return True if a call is permitted (closed or half-open after cooldown)."""
        async with self._lock:
            if self._opened_at is None:
                return True
            return (time.monotonic() - self._opened_at) >= self.cooldown_sec

    async def record_success(self) -> None:
        """Reset failure counters after a successful call."""
        async with self._lock:
            self._failures = 0
            self._opened_at = None

    async def record_failure(self) -> None:
        """Increment failure count and open circuit when threshold is reached."""
        async with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._opened_at = time.monotonic()


@runtime_checkable
class LLMProvider(Protocol):
    """Unified async interface implemented by all model providers."""

    model: str

    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        stage: str = "agent",
    ) -> LLMResponse:
        """Generate a completion (optionally with structured tool calls)."""
        ...


async def with_provider_resilience(
    call: Callable[[], Awaitable[LLMResponse]],
    breaker: CircuitBreaker | None = None,
    attempts: int = 3,
) -> LLMResponse:
    """Execute an LLM call with circuit-breaker checks and exponential jittered retries."""
    if breaker is not None and not await breaker.allow_request():
        raise CircuitOpenError("Provider circuit breaker is open due to repeated failures.")

    @retry(
        retry=retry_if_exception_type(ProviderTransientError),
        stop=stop_after_attempt(attempts),
        wait=wait_random_exponential(multiplier=0.5, max=8.0),
        reraise=True,
    )
    async def _invoke() -> LLMResponse:
        return await call()

    try:
        response = await _invoke()
    except ProviderTransientError:
        if breaker is not None:
            await breaker.record_failure()
        raise
    except Exception:
        raise

    if breaker is not None:
        await breaker.record_success()
    return response

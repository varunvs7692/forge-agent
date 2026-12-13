"""Per-model token pricing table and cost estimation helpers."""

from __future__ import annotations

from forge_agent.core.models import TokenUsage

# USD per 1,000,000 tokens: (input_per_1m, cached_input_per_1m, output_per_1m)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    "gpt-4o": (2.50, 1.25, 10.00),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "gpt-4.1": (2.00, 0.50, 8.00),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "o3-mini": (1.10, 0.55, 4.40),
    "claude-3-7-sonnet": (3.00, 0.30, 15.00),
    "claude-sonnet-4": (3.00, 0.30, 15.00),
    "claude-3-5-haiku": (0.80, 0.08, 4.00),
    "gemini-2.5-pro": (1.25, 0.31, 10.00),
    "gemini-2.5-flash": (0.15, 0.0375, 0.60),
    "gemini-3.5-flash": (0.15, 0.0375, 0.60),
    "gemini-3.5-flash-lite": (0.10, 0.025, 0.40),
    "replay-solver-v1": (0.15, 0.075, 0.60),  # Modeled at mini-tier for realistic cost deltas
    "local-ollama": (0.0, 0.0, 0.0),
}


def estimate_cost_usd(model: str, usage: TokenUsage) -> float:
    """Estimate USD cost from token counts using prefix-matched pricing tiers."""
    normalized = model.lower()
    rates = MODEL_PRICING_PER_1M.get(normalized)
    if rates is None:
        for prefix, candidate in MODEL_PRICING_PER_1M.items():
            if prefix in normalized:
                rates = candidate
                break
    if rates is None:
        rates = MODEL_PRICING_PER_1M["gpt-4o-mini"]

    input_rate, cached_rate, output_rate = rates
    non_cached_prompt = max(0, usage.prompt_tokens - usage.cached_tokens)
    cost = (
        (non_cached_prompt / 1_000_000.0) * input_rate
        + (usage.cached_tokens / 1_000_000.0) * cached_rate
        + (usage.completion_tokens / 1_000_000.0) * output_rate
    )
    return round(cost, 6)

"""Real LLM evaluation harness across forge-bench-v1 seeds -> results/real_llm.md."""

from __future__ import annotations

import argparse
import asyncio
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from forge_agent.agents.orchestrator import run_benchmark_task
from forge_agent.core.config import ForgeSettings
from forge_agent.core.models import (
    AgentMode,
    FailureMode,
    LLMMessage,
    LLMResponse,
    RetrievalMode,
    RunMetrics,
)
from forge_agent.evals.tasks import get_builtin_tasks
from forge_agent.providers.base import LLMProvider
from forge_agent.providers.factory import build_provider
from forge_agent.sandbox.runner import build_sandbox


class _TemperatureWrapperProvider(LLMProvider):
    """Wrap an LLMProvider to apply explicit evaluation sampling temperature across seeds."""

    def __init__(self, inner: LLMProvider, sample_temp: float) -> None:
        self._inner = inner
        self.model = inner.model
        self._sample_temp = sample_temp

    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, object]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        stage: str = "agent",
    ) -> LLMResponse:
        eff_temp = self._sample_temp if temperature == 0.0 else temperature
        eff_max = min(max_tokens, 220) if "SmolLM2" in self.model else max_tokens
        return await self._inner.complete(
            messages=messages,
            tools=tools,
            temperature=eff_temp,
            max_tokens=eff_max,
            stage=stage,
        )


def _resolve_provider_name(requested: str) -> tuple[str, str]:
    if requested != "auto":
        return requested, f"explicit --provider={requested}"
    env_prov = os.getenv("FORGE_PROVIDER", "").strip().lower()
    if env_prov in {"openai", "anthropic", "ollama", "local_hf"}:
        return env_prov, f"FORGE_PROVIDER={env_prov}"
    if os.getenv("FORGE_ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic", "detected Anthropic API key"
    if os.getenv("FORGE_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY"):
        return "openai", "detected OpenAI API key"
    return "local_hf", "fallback (OPENAI_API_KEY & ANTHROPIC_API_KEY unset)"


async def _run_eval(
    provider_name: str,
    model_name: str,
    seeds: list[int],
    task_limit: int,
    max_steps: int,
    sample_temp: float,
) -> tuple[list[dict[str, object]], list[RunMetrics], str]:
    tasks = get_builtin_tasks()[:task_limit]
    cfg = ForgeSettings(
        provider=provider_name,  # type: ignore[arg-type]
        model=model_name,
        max_steps=max_steps,
        openai_api_key=os.getenv("FORGE_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY"),
        anthropic_api_key=os.getenv("FORGE_ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_API_KEY"),
    )
    base_provider = build_provider(cfg)
    sandbox = build_sandbox(cfg.sandbox_backend, cfg.docker_image)

    seed_summaries: list[dict[str, object]] = []
    all_runs: list[RunMetrics] = []

    for seed in seeds:
        torch.manual_seed(seed)
        wrapped = (
            _TemperatureWrapperProvider(base_provider, sample_temp=sample_temp)
            if sample_temp > 0.0
            else base_provider
        )
        seed_runs: list[RunMetrics] = []
        for task in tasks:
            metrics, _spans = await run_benchmark_task(
                task=task,
                mode=AgentMode.SINGLE_AGENT,
                retrieval_mode=RetrievalMode.HYBRID_RRF,
                provider=wrapped,
                sandbox=sandbox,
                store=None,
                settings=cfg,
            )
            seed_runs.append(metrics)
            all_runs.append(metrics)

        resolved = sum(1 for r in seed_runs if r.resolved)
        lats = [r.latency_ms for r in seed_runs]
        toks = [r.usage.total_tokens for r in seed_runs]
        costs = [r.cost_usd for r in seed_runs]
        seed_summaries.append(
            {
                "seed": seed,
                "resolved": resolved,
                "total": len(seed_runs),
                "pass_rate": round(resolved / max(1, len(seed_runs)), 4),
                "mean_cost_usd": round(sum(costs) / max(1, len(costs)), 6),
                "mean_tokens": round(sum(toks) / max(1, len(toks)), 1),
                "p50_latency_ms": round(float(np.percentile(lats, 50)), 2) if lats else 0.0,
            }
        )

    return seed_summaries, all_runs, base_provider.model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real (non-replay) LLM eval on forge-bench-v1")
    parser.add_argument(
        "--provider",
        default="auto",
        choices=["auto", "openai", "anthropic", "ollama", "local_hf"],
    )
    parser.add_argument("--model", default="")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.35)
    args = parser.parse_args()

    prov, prov_reason = _resolve_provider_name(args.provider)
    model_name = args.model or (
        "claude-3-5-haiku-latest"
        if prov == "anthropic"
        else ("gpt-4o-mini" if prov == "openai" else "HuggingFaceTB/SmolLM2-135M-Instruct")
    )
    seeds = [42 + i for i in range(args.seeds)]
    seed_rows, all_runs, actual_model = asyncio.run(
        _run_eval(
            provider_name=prov,
            model_name=model_name,
            seeds=seeds,
            task_limit=args.limit,
            max_steps=args.max_steps,
            sample_temp=args.temperature,
        )
    )

    total_resolved = sum(1 for r in all_runs if r.resolved)
    overall_pass = round(total_resolved / max(1, len(all_runs)), 4)
    overall_cost = round(sum(r.cost_usd for r in all_runs) / max(1, len(all_runs)), 6)
    overall_p50 = round(float(np.percentile([r.latency_ms for r in all_runs], 50)), 2)
    overall_tok = round(sum(r.usage.total_tokens for r in all_runs) / max(1, len(all_runs)), 1)
    failures = Counter(r.failure_mode.value for r in all_runs if not r.resolved)

    repo_root = Path(__file__).resolve().parents[1]
    out_path = repo_root / "results" / "real_llm.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tracked_modes = (
        FailureMode.CONTEXT_MISS.value,
        FailureMode.TEST_FAILURE.value,
        FailureMode.SYNTAX_ERROR.value,
        FailureMode.BUDGET_EXCEEDED.value,
        FailureMode.GUARDRAIL_BLOCKED.value,
        FailureMode.TOOL_MISUSE.value,
        FailureMode.PROVIDER_ERROR.value,
    )
    lines = [
        "# Real LLM Evaluation (`forge-bench-v1`, 12 Tasks x 3 Seeds)",
        "",
        f"- **Provider Executed:** `{prov}` (`{actual_model}`) — *{prov_reason}*",
        (
            f"- **Runs Executed:** `{len(all_runs)}` (`{args.limit}` tasks x `{args.seeds}` seeds"
            f", `max_steps={args.max_steps}`, `temp={args.temperature}`)"
        ),
        (
            "- **Offline Deterministic Reference (`replay-solver-v1`):** Labeled strictly as "
            "**CI mechanics test** (verifies orchestrator, HITL, and sandbox mechanics)."
        ),
        "",
        "## Per-Seed Summary",
        "",
        "| Seed | Resolved | Pass@1 | Mean Tokens | Mean Cost (USD) | p50 Latency (ms) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in seed_rows:
        lines.append(
            f"| {row['seed']} | {row['resolved']}/{row['total']} | "
            f"{float(row['pass_rate']):.1%} | {row['mean_tokens']} | "
            f"${float(row['mean_cost_usd']):.6f} | {row['p50_latency_ms']} |"
        )
    lines.extend(
        [
            (
                f"| **Mean ({args.seeds} seeds)** | **{total_resolved}/{len(all_runs)}** | "
                f"**{overall_pass:.1%}** | **{overall_tok}** | "
                f"**${overall_cost:.6f}** | **{overall_p50}** |"
            ),
            "",
            "## Failure Mode Breakdown (Non-Resolved Runs)",
            "",
            "| Failure Mode | Count | Share of Runs |",
            "|---|---:|---:|",
        ]
    )
    for mode_key in tracked_modes:
        cnt = failures.get(mode_key, 0)
        lines.append(f"| `{mode_key}` | {cnt} | {cnt / max(1, len(all_runs)):.1%} |")
    for mode_key, cnt in sorted(failures.items()):
        if mode_key not in tracked_modes:
            lines.append(f"| `{mode_key}` | {cnt} | {cnt / max(1, len(all_runs)):.1%} |")

    has_openai = bool(os.getenv("OPENAI_API_KEY") or os.getenv("FORGE_OPENAI_API_KEY"))
    has_anthropic = bool(
        os.getenv("ANTHROPIC_API_KEY") or os.getenv("FORGE_ANTHROPIC_API_KEY")
    )
    lines.extend(
        [
            "",
            "## Honest Evaluation Notes",
            "",
            f"- `OPENAI_API_KEY` set: `{has_openai}` | `ANTHROPIC_API_KEY` set: `{has_anthropic}`.",
            (
                "- To benchmark frontier models (`GPT-4o-mini` / `Claude Haiku`), set "
                "`FORGE_PROVIDER=anthropic` (or `openai`) with an API key and re-run."
            ),
        ]
    )
    report = "\n".join(lines) + "\n"
    out_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()

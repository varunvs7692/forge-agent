"""Async evaluation runner and multi-arm ablation study generator."""

from __future__ import annotations

import asyncio
import uuid
from collections import Counter
from dataclasses import dataclass

import numpy as np

from forge_agent.agents.orchestrator import run_benchmark_task
from forge_agent.core.config import ForgeSettings, get_settings
from forge_agent.core.models import (
    AblationArmSummary,
    AblationReport,
    AgentMode,
    BenchmarkTask,
    RetrievalMode,
    RunMetrics,
)
from forge_agent.observability.store import TelemetryStore
from forge_agent.providers.base import LLMProvider
from forge_agent.providers.factory import build_provider
from forge_agent.sandbox.runner import SandboxBackend, build_sandbox


@dataclass(frozen=True)
class AblationArmConfig:
    """Named architecture configuration compared in an ablation study."""

    name: str
    mode: AgentMode
    retrieval_mode: RetrievalMode


DEFAULT_ABLATION_ARMS: tuple[AblationArmConfig, ...] = (
    AblationArmConfig(
        name="Single-Agent (Grep)",
        mode=AgentMode.SINGLE_AGENT,
        retrieval_mode=RetrievalMode.GREP,
    ),
    AblationArmConfig(
        name="Multi-Agent (BM25 + Critic)",
        mode=AgentMode.MULTI_AGENT_BM25,
        retrieval_mode=RetrievalMode.BM25,
    ),
    AblationArmConfig(
        name="Multi-Agent (Hybrid, No Critic)",
        mode=AgentMode.MULTI_AGENT_NO_CRITIC,
        retrieval_mode=RetrievalMode.HYBRID_RRF,
    ),
    AblationArmConfig(
        name="Multi-Agent Full (Hybrid + Critic)",
        mode=AgentMode.MULTI_AGENT,
        retrieval_mode=RetrievalMode.HYBRID_RRF,
    ),
)


def summarize_arm(
    arm: AblationArmConfig, results: list[RunMetrics]
) -> AblationArmSummary:
    """Compute pass rate, latency percentiles, token means, and failure taxonomy."""
    total = len(results)
    if total == 0:
        return AblationArmSummary(
            arm_name=arm.name,
            mode=arm.mode,
            retrieval_mode=arm.retrieval_mode,
            total_tasks=0,
            resolved_tasks=0,
            pass_rate=0.0,
            mean_cost_usd=0.0,
            cost_per_resolved_usd=None,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
            mean_tokens=0.0,
            mean_steps=0.0,
        )

    resolved = sum(1 for r in results if r.resolved)
    total_cost = sum(r.cost_usd for r in results)
    latencies = [r.latency_ms for r in results]
    tokens = [r.usage.total_tokens for r in results]
    steps = [r.steps for r in results]
    failures = Counter(r.failure_mode.value for r in results if not r.resolved)

    return AblationArmSummary(
        arm_name=arm.name,
        mode=arm.mode,
        retrieval_mode=arm.retrieval_mode,
        total_tasks=total,
        resolved_tasks=resolved,
        pass_rate=round(resolved / total, 4),
        mean_cost_usd=round(total_cost / total, 6),
        cost_per_resolved_usd=round(total_cost / resolved, 6) if resolved > 0 else None,
        p50_latency_ms=round(float(np.percentile(latencies, 50)), 2),
        p95_latency_ms=round(float(np.percentile(latencies, 95)), 2),
        mean_tokens=round(sum(tokens) / total, 1),
        mean_steps=round(sum(steps) / total, 2),
        failure_breakdown=dict(sorted(failures.items())),
    )


async def evaluate_suite(
    tasks: list[BenchmarkTask],
    mode: AgentMode = AgentMode.MULTI_AGENT,
    retrieval_mode: RetrievalMode | None = None,
    provider: LLMProvider | None = None,
    sandbox: SandboxBackend | None = None,
    store: TelemetryStore | None = None,
    settings: ForgeSettings | None = None,
    concurrency: int = 3,
) -> list[RunMetrics]:
    """Evaluate a list of BenchmarkTasks with bounded async concurrency."""
    cfg = settings or get_settings()
    active_provider = provider or build_provider(cfg)
    active_sandbox = sandbox or build_sandbox(cfg.sandbox_backend, cfg.docker_image)
    active_store = store or TelemetryStore(cfg.db_path)

    sem = asyncio.Semaphore(max(1, concurrency))

    async def _run_one(task: BenchmarkTask) -> RunMetrics:
        async with sem:
            metrics, _spans = await run_benchmark_task(
                task=task,
                mode=mode,
                retrieval_mode=retrieval_mode,
                provider=active_provider,
                sandbox=active_sandbox,
                store=active_store,
                settings=cfg,
            )
            return metrics

    return list(await asyncio.gather(*(_run_one(t) for t in tasks)))


async def run_ablation_study(
    tasks: list[BenchmarkTask],
    dataset_name: str = "forge-bench-v1",
    arms: tuple[AblationArmConfig, ...] = DEFAULT_ABLATION_ARMS,
    provider: LLMProvider | None = None,
    sandbox: SandboxBackend | None = None,
    store: TelemetryStore | None = None,
    settings: ForgeSettings | None = None,
    concurrency: int = 3,
) -> AblationReport:
    """Run all ablation arms over the same dataset and persist an AblationReport."""
    cfg = settings or get_settings()
    active_provider = provider or build_provider(cfg)
    active_sandbox = sandbox or build_sandbox(cfg.sandbox_backend, cfg.docker_image)
    active_store = store or TelemetryStore(cfg.db_path)

    arm_summaries: list[AblationArmSummary] = []
    all_results: list[RunMetrics] = []

    for arm in arms:
        arm_results = await evaluate_suite(
            tasks=tasks,
            mode=arm.mode,
            retrieval_mode=arm.retrieval_mode,
            provider=active_provider,
            sandbox=active_sandbox,
            store=active_store,
            settings=cfg,
            concurrency=concurrency,
        )
        arm_summaries.append(summarize_arm(arm, arm_results))
        all_results.extend(arm_results)

    report = AblationReport(
        report_id=f"ablate_{uuid.uuid4().hex[:10]}",
        dataset_name=dataset_name,
        model=active_provider.model,
        arms=arm_summaries,
        results=all_results,
    )
    active_store.save_ablation_report(report)
    return report


def render_ablation_markdown(report: AblationReport) -> str:
    """Format an AblationReport as a recruiter/paper-ready Markdown summary table."""
    lines = [
        f"# Ablation Benchmark Report (`{report.dataset_name}`)",
        "",
        f"- **Report ID:** `{report.report_id}`",
        f"- **Model / Solver:** `{report.model}`",
        f"- **Generated:** `{report.created_at.isoformat()}`",
        "",
        "| Architecture Arm | Pass@1 | Resolved | Mean Cost | Cost / Solved | "
        "p50 (ms) | p95 (ms) | Mean Tokens | Mean Steps | Failures |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for arm in report.arms:
        cost_solved = (
            f"${arm.cost_per_resolved_usd:.5f}"
            if arm.cost_per_resolved_usd is not None
            else "N/A"
        )
        fail_str = (
            ", ".join(f"{k}:{v}" for k, v in arm.failure_breakdown.items())
            if arm.failure_breakdown
            else "none"
        )
        lines.append(
            f"| {arm.arm_name} | {arm.pass_rate * 100:.1f}% | "
            f"{arm.resolved_tasks}/{arm.total_tasks} | ${arm.mean_cost_usd:.5f} | "
            f"{cost_solved} | {arm.p50_latency_ms:.1f} | {arm.p95_latency_ms:.1f} | "
            f"{arm.mean_tokens:.0f} | {arm.mean_steps:.1f} | {fail_str} |"
        )
    return "\n".join(lines) + "\n"

"""Test-time compute scaling curves (architectural + unbiased neural pass@k)."""

from __future__ import annotations

import ast
import json
import math
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from forge_agent.agents.orchestrator import materialize_task_workspace, run_benchmark_task
from forge_agent.core.config import ForgeSettings, get_settings
from forge_agent.core.models import AgentMode, BenchmarkTask, LLMMessage, RetrievalMode
from forge_agent.providers.base import LLMProvider
from forge_agent.providers.hf_provider import LocalTransformersProvider
from forge_agent.providers.replay_provider import ReplayCodingProvider
from forge_agent.research._utils import select_target_code_file
from forge_agent.sandbox.runner import SandboxBackend, build_sandbox

_FENCE_PY_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{.*?\}", re.DOTALL)


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Compute Chen et al. (2021) unbiased pass@k: 1 - C(n-c, k) / C(n, k)."""
    if n <= 0 or k <= 0 or c <= 0:
        return 0.0
    eff_k = min(k, n)
    if n - c < eff_k:
        return 1.0
    return round(1.0 - math.comb(n - c, eff_k) / math.comb(n, eff_k), 4)


class ArchitectureScalingPoint(BaseModel):
    """Measured performance & compute cost of one agent architecture arm."""

    arm_name: str
    mode: AgentMode
    rollout_budget: int
    total_tasks: int
    resolved_tasks: int
    pass_rate: float
    mean_tokens: float
    mean_cost_usd: float
    p50_latency_ms: float


class NeuralScalingPoint(BaseModel):
    """Unbiased pass@k curve point from stochastic local LLM rollouts."""

    k: int
    n_samples_per_task: int
    mean_pass_at_k: float
    mean_tokens_spent: float
    mean_latency_ms: float


class NeuralTaskSampleBreakdown(BaseModel):
    """Per-task summary across N stochastic local SLM rollouts."""

    task_id: str
    n_samples: int
    correct_count: int
    ast_valid_count: int
    format_valid_count: int
    pass_at_1: float
    pass_at_k: dict[str, float] = Field(default_factory=dict)


class ScalingStudyReport(BaseModel):
    """Combined architectural & stochastic neural test-time compute scaling report."""

    report_id: str
    architecture_model: str
    architecture_curve: list[ArchitectureScalingPoint] = Field(default_factory=list)
    neural_model: str | None = None
    neural_temperature: float | None = None
    neural_tasks_evaluated: int = 0
    neural_ast_valid_rate: float = 0.0
    neural_format_valid_rate: float = 0.0
    neural_pass_at_k_curve: list[NeuralScalingPoint] = Field(default_factory=list)
    neural_task_breakdown: list[NeuralTaskSampleBreakdown] = Field(default_factory=list)


def _extract_patched_source(raw_text: str, original_source: str) -> tuple[str | None, bool]:
    """Parse search/replace JSON or fenced Python code from an LLM completion."""
    for match in _JSON_OBJ_RE.finditer(raw_text):
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and "search" in payload and "replace" in payload:
            search = str(payload["search"])
            replace = str(payload["replace"])
            if search and search in original_source:
                return original_source.replace(search, replace, 1), True
    fence = _FENCE_PY_RE.search(raw_text)
    if fence:
        code = fence.group(1).strip() + "\n"
        if code.strip():
            return code, True
    if "def " in raw_text or "class " in raw_text:
        return raw_text.strip() + "\n", False
    return None, False


def _is_valid_python(code: str) -> bool:
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


async def run_neural_pass_at_k_eval(
    tasks: list[BenchmarkTask],
    provider: LLMProvider | None = None,
    sandbox: SandboxBackend | None = None,
    settings: ForgeSettings | None = None,
    n_samples: int = 4,
    temperature: float = 0.75,
    max_tokens: int = 220,
    ks: tuple[int, ...] = (1, 2, 4),
) -> tuple[list[NeuralScalingPoint], list[NeuralTaskSampleBreakdown], dict[str, Any]]:
    """Run stochastic local SLM Best-of-N rollouts and compute unbiased pass@1..k."""
    cfg = settings or get_settings()
    active_provider = provider or LocalTransformersProvider(
        model="HuggingFaceTB/SmolLM2-135M-Instruct"
    )
    active_sandbox = sandbox or build_sandbox(cfg.sandbox_backend, cfg.docker_image)

    eff_ks = tuple(sorted({k for k in ks if 1 <= k <= n_samples}))
    breakdowns: list[NeuralTaskSampleBreakdown] = []
    tokens_by_sample: list[list[int]] = []
    latencies_by_sample: list[list[float]] = []
    ast_valid_total = 0
    format_valid_total = 0
    sample_total = 0

    for task in tasks:
        target_rel = select_target_code_file(task)
        orig_src = task.files[target_rel]
        prompt = (
            f"Fix the bug described below in `{target_rel}`.\n"
            f"Issue: {task.title}. {task.description}\n\n"
            f"Current `{target_rel}`:\n```python\n{orig_src}```\n\n"
            'Return either JSON {"search": "...", "replace": "..."} or the full fixed '
            "Python file inside ```python```."
        )
        correct = 0
        task_ast_valid = 0
        task_format_valid = 0
        task_tokens: list[int] = []
        task_latencies: list[float] = []

        for sample_idx in range(n_samples):
            t0 = time.perf_counter()
            resp = await active_provider.complete(
                messages=[
                    LLMMessage(
                        role="system",
                        content="You are an expert Python bug-fix assistant.",
                    ),
                    LLMMessage(
                        role="user",
                        content=f"{prompt}\n[attempt={sample_idx + 1}]",
                    ),
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                stage="neural_scaling",
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            task_tokens.append(resp.usage.total_tokens)
            task_latencies.append(elapsed_ms)
            sample_total += 1

            cand_src, fmt_ok = _extract_patched_source(resp.content, orig_src)
            if fmt_ok:
                format_valid_total += 1
                task_format_valid += 1
            if cand_src is None or not _is_valid_python(cand_src):
                continue

            ast_valid_total += 1
            task_ast_valid += 1

            tmp_dir = Path(tempfile.mkdtemp(prefix=f"forge_nk_{task.task_id}_"))
            try:
                cand_files = dict(task.files)
                cand_files[target_rel] = cand_src
                materialize_task_workspace(task.model_copy(update={"files": cand_files}), tmp_dir)
                run_res = await active_sandbox.run_command(
                    workspace=tmp_dir,
                    command=task.test_command,
                    timeout_sec=cfg.sandbox_timeout_sec,
                )
                if run_res.exit_code == 0 and not run_res.timed_out:
                    correct += 1
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        tokens_by_sample.append(task_tokens)
        latencies_by_sample.append(task_latencies)
        pass_map = {
            f"pass@{k}": unbiased_pass_at_k(n_samples, correct, k) for k in eff_ks
        }
        breakdowns.append(
            NeuralTaskSampleBreakdown(
                task_id=task.task_id,
                n_samples=n_samples,
                correct_count=correct,
                ast_valid_count=task_ast_valid,
                format_valid_count=task_format_valid,
                pass_at_1=unbiased_pass_at_k(n_samples, correct, 1),
                pass_at_k=pass_map,
            )
        )

    curve: list[NeuralScalingPoint] = []
    n_tasks = max(1, len(breakdowns))
    for k in eff_ks:
        mean_pass = sum(b.pass_at_k[f"pass@{k}"] for b in breakdowns) / n_tasks
        mean_tok = sum(sum(ts[:k]) for ts in tokens_by_sample) / n_tasks
        mean_lat = sum(sum(ls[:k]) for ls in latencies_by_sample) / n_tasks
        curve.append(
            NeuralScalingPoint(
                k=k,
                n_samples_per_task=n_samples,
                mean_pass_at_k=round(mean_pass, 4),
                mean_tokens_spent=round(mean_tok, 1),
                mean_latency_ms=round(mean_lat, 2),
            )
        )

    summary_meta: dict[str, Any] = {
        "model": active_provider.model,
        "temperature": temperature,
        "ast_valid_rate": round(ast_valid_total / max(1, sample_total), 4),
        "format_valid_rate": round(format_valid_total / max(1, sample_total), 4),
    }
    return curve, breakdowns, summary_meta


async def run_test_time_scaling_study(
    tasks: list[BenchmarkTask],
    provider: LLMProvider | None = None,
    sandbox: SandboxBackend | None = None,
    settings: ForgeSettings | None = None,
    include_neural: bool = False,
    neural_provider: LLMProvider | None = None,
    neural_tasks_limit: int = 4,
    neural_samples: int = 4,
) -> ScalingStudyReport:
    """Evaluate architectural scaling (Single -> Multi -> Best-of-N -> MCTS) & optional neural."""
    cfg = settings or get_settings()
    active_provider = provider or ReplayCodingProvider(model="replay-solver-v1")
    active_sandbox = sandbox or build_sandbox(cfg.sandbox_backend, cfg.docker_image)

    arms: tuple[tuple[str, AgentMode, RetrievalMode, int], ...] = (
        ("Single-Agent ReAct (k=1)", AgentMode.SINGLE_AGENT, RetrievalMode.GREP, 1),
        ("Multi-Agent Pipeline (k=1)", AgentMode.MULTI_AGENT, RetrievalMode.HYBRID_RRF, 1),
        ("Best-of-N Swarm (N=3)", AgentMode.BEST_OF_N, RetrievalMode.HYBRID_RRF, 3),
        ("MCTS UCB1 Tree Search (R=4)", AgentMode.MCTS_TREE_SEARCH, RetrievalMode.HYBRID_RRF, 4),
    )

    arch_points: list[ArchitectureScalingPoint] = []
    for arm_name, mode, ret_mode, budget in arms:
        resolved = 0
        tokens: list[int] = []
        costs: list[float] = []
        latencies: list[float] = []
        for task in tasks:
            metrics, _spans = await run_benchmark_task(
                task=task,
                mode=mode,
                retrieval_mode=ret_mode,
                provider=active_provider,
                sandbox=active_sandbox,
                store=None,
                settings=cfg,
            )
            if metrics.resolved:
                resolved += 1
            tokens.append(metrics.usage.total_tokens)
            costs.append(metrics.cost_usd)
            latencies.append(metrics.latency_ms)

        n = max(1, len(tasks))
        arch_points.append(
            ArchitectureScalingPoint(
                arm_name=arm_name,
                mode=mode,
                rollout_budget=budget,
                total_tasks=len(tasks),
                resolved_tasks=resolved,
                pass_rate=round(resolved / n, 4),
                mean_tokens=round(sum(tokens) / n, 1),
                mean_cost_usd=round(sum(costs) / n, 6),
                p50_latency_ms=round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0,
            )
        )

    neural_curve: list[NeuralScalingPoint] = []
    neural_breakdown: list[NeuralTaskSampleBreakdown] = []
    neural_meta: dict[str, Any] = {}
    if include_neural:
        neural_subset = tasks[: max(1, neural_tasks_limit)]
        neural_curve, neural_breakdown, neural_meta = await run_neural_pass_at_k_eval(
            tasks=neural_subset,
            provider=neural_provider,
            sandbox=active_sandbox,
            settings=cfg,
            n_samples=neural_samples,
        )

    return ScalingStudyReport(
        report_id=f"scale_{uuid.uuid4().hex[:10]}",
        architecture_model=active_provider.model,
        architecture_curve=arch_points,
        neural_model=neural_meta.get("model"),
        neural_temperature=neural_meta.get("temperature"),
        neural_tasks_evaluated=len(neural_breakdown),
        neural_ast_valid_rate=float(neural_meta.get("ast_valid_rate", 0.0)),
        neural_format_valid_rate=float(neural_meta.get("format_valid_rate", 0.0)),
        neural_pass_at_k_curve=neural_curve,
        neural_task_breakdown=neural_breakdown,
    )


__all__ = [
    "ArchitectureScalingPoint",
    "NeuralScalingPoint",
    "NeuralTaskSampleBreakdown",
    "ScalingStudyReport",
    "run_neural_pass_at_k_eval",
    "run_test_time_scaling_study",
    "unbiased_pass_at_k",
]

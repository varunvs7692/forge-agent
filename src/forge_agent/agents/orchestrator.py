"""High-level run orchestrator wiring workspace isolation, agents, sandbox, and telemetry."""

from __future__ import annotations

import shutil
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from forge_agent.agents.best_of_n import run_best_of_n_swarm
from forge_agent.agents.multi_agent import run_multi_agent
from forge_agent.agents.single_agent import run_single_agent
from forge_agent.agents.tools import ToolRegistry
from forge_agent.agents.tree_search import run_mcts_tree_search
from forge_agent.core.config import ForgeSettings, get_settings
from forge_agent.core.models import (
    AgentMode,
    BenchmarkTask,
    FailureMode,
    RetrievalMode,
    RunMetrics,
    SpanRecord,
)
from forge_agent.observability.store import TelemetryStore
from forge_agent.observability.tracer import RunTracer
from forge_agent.providers.base import LLMProvider
from forge_agent.providers.factory import build_provider
from forge_agent.retrieval.ast_map import iter_repo_files
from forge_agent.retrieval.hybrid_retriever import HybridCodeRetriever
from forge_agent.retrieval.rag_bench_client import RagBenchClient
from forge_agent.sandbox.guardrails import PatchAssessment
from forge_agent.sandbox.hitl import ApprovalBroker, ApprovalPolicy
from forge_agent.sandbox.runner import SandboxBackend, build_sandbox


def _mode_defaults(mode: AgentMode) -> tuple[RetrievalMode, bool]:
    if mode == AgentMode.SINGLE_AGENT:
        return RetrievalMode.GREP, False
    if mode == AgentMode.MULTI_AGENT_BM25:
        return RetrievalMode.BM25, True
    if mode == AgentMode.MULTI_AGENT_NO_CRITIC:
        return RetrievalMode.HYBRID_RRF, False
    return RetrievalMode.HYBRID_RRF, True


def materialize_task_workspace(task: BenchmarkTask, target_dir: Path) -> None:
    """Write all files of a BenchmarkTask into `target_dir` safely."""
    root = target_dir.resolve()
    for rel_path, content in task.files.items():
        dest = (root / rel_path).resolve()
        dest.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")


def _apply_reflexion_memory(
    issue_description: str,
    task_id: str,
    enable_reflexion_memory: bool,
    memory_db_path: Path | None,
    cfg: ForgeSettings,
) -> tuple[str, Any]:
    if not enable_reflexion_memory:
        return issue_description, None
    from forge_agent.research.memory import PersistentReflexionMemory

    active_memory = PersistentReflexionMemory(memory_db_path or cfg.db_path)
    mem_hits = active_memory.retrieve_similar(
        query=issue_description,
        top_k=2,
        exclude_task_id=task_id,
    )
    mem_prompt = active_memory.format_memory_prompt(mem_hits)
    eff_issue = f"{issue_description}\n\n{mem_prompt}" if mem_prompt else issue_description
    return eff_issue, active_memory


async def _dispatch_agent_mode(
    mode: AgentMode,
    workspace: Path,
    eff_issue_description: str,
    test_command: str,
    active_provider: LLMProvider,
    active_sandbox: SandboxBackend,
    tools: ToolRegistry,
    tracer: RunTracer,
    cfg: ForgeSettings,
    eff_retrieval: RetrievalMode,
    enable_critic: bool,
) -> tuple[Any, list[str] | None, str | None]:
    if mode == AgentMode.BEST_OF_N:
        return await run_best_of_n_swarm(
            workspace=workspace,
            issue_description=eff_issue_description,
            test_command=test_command,
            provider=active_provider,
            sandbox=active_sandbox,
            tracer=tracer,
            cfg=cfg,
        )
    if mode == AgentMode.MCTS_TREE_SEARCH:
        outcome, swarm_files, swarm_diff, _mcts_nodes = await run_mcts_tree_search(
            workspace=workspace,
            issue_description=eff_issue_description,
            test_command=test_command,
            provider=active_provider,
            sandbox=active_sandbox,
            tracer=tracer,
            cfg=cfg,
        )
        return outcome, swarm_files, swarm_diff
    if mode == AgentMode.SINGLE_AGENT:
        outcome = await run_single_agent(
            issue_description=eff_issue_description,
            test_command=test_command,
            provider=active_provider,
            tools=tools,
            tracer=tracer,
            max_steps=cfg.max_steps,
            max_cost_usd=cfg.max_cost_usd,
        )
        return outcome, None, None
    outcome = await run_multi_agent(
        issue_description=eff_issue_description,
        test_command=test_command,
        provider=active_provider,
        tools=tools,
        tracer=tracer,
        retrieval_mode=eff_retrieval,
        enable_critic=enable_critic,
        max_steps=cfg.max_steps,
        max_repairs=cfg.max_repairs,
        max_cost_usd=cfg.max_cost_usd,
        max_context_tokens=cfg.max_context_tokens,
    )
    return outcome, None, None


async def _enforce_swarm_hitl(
    mode: AgentMode,
    workspace: Path,
    run_id: str,
    broker: ApprovalBroker,
    outcome: Any,
    swarm_files: list[str] | None,
    swarm_diff: str | None,
    baseline_files: dict[str, bytes],
) -> tuple[list[str] | None, str | None]:
    if mode not in {AgentMode.BEST_OF_N, AgentMode.MCTS_TREE_SEARCH}:
        return swarm_files, swarm_diff
    if not broker.policy.require_hitl or not swarm_diff:
        return swarm_files, swarm_diff

    changed_lines = sum(
        1
        for line in swarm_diff.splitlines()
        if (line.startswith("+") or line.startswith("-"))
        and not line.startswith(("+++", "---"))
    )
    swarm_assessment = PatchAssessment(
        path=", ".join(swarm_files or ["workspace"]),
        syntax_valid=True,
        lines_changed=changed_lines,
        risk_score=round(min(1.0, changed_lines / 120.0), 3),
        risk_reasons=[f"{mode.value}_swarm_patch"],
        unified_diff=swarm_diff,
    )
    decision = await broker.request_approval(
        run_id=run_id,
        assessment=swarm_assessment,
        reason=f"Swarm patch in {mode.value} mode requires HITL approval",
    )
    if decision.approved:
        return swarm_files, swarm_diff

    ws_root = workspace.resolve()
    for rel in swarm_files or []:
        target = (ws_root / rel).resolve()
        if rel in baseline_files:
            target.write_bytes(baseline_files[rel])
        elif target.exists():
            target.unlink()
    outcome.failure_mode = FailureMode.HITL_REJECTED
    outcome.summary = f"HITL rejected {mode.value} patch: {decision.comment}"
    return [], ""


def _record_memory_lesson(
    active_memory: Any,
    task_id: str,
    mode: AgentMode,
    issue_description: str,
    metrics: RunMetrics,
    fail_mode: FailureMode,
) -> None:
    if active_memory is None:
        return
    files_touched = ", ".join(metrics.files_modified) or "code"
    lesson_body = (
        f"Resolved in {metrics.steps} steps touching {files_touched}."
        if metrics.resolved
        else f"Failed ({fail_mode.value}): {metrics.test_output[-180:]}"
    )
    active_memory.record_lesson(
        task_id=task_id,
        category=mode.value,
        issue_summary=issue_description[:300],
        failure_mode=fail_mode.value,
        lesson_text=lesson_body,
        resolved_after=metrics.resolved,
    )


def _snapshot_baseline_files(
    workspace: Path,
    mode: AgentMode,
    broker: ApprovalBroker,
) -> dict[str, bytes]:
    if (
        mode not in {AgentMode.BEST_OF_N, AgentMode.MCTS_TREE_SEARCH}
        or not broker.policy.require_hitl
    ):
        return {}
    ws_root = workspace.resolve()
    return {p.relative_to(ws_root).as_posix(): p.read_bytes() for p in iter_repo_files(ws_root)}


def _build_provider_error_metrics(
    run_id: str,
    task_id: str,
    mode: AgentMode,
    retrieval_mode: RetrievalMode,
    model: str,
    started: float,
    error: str,
    active_store: TelemetryStore | None,
) -> RunMetrics:
    metrics = RunMetrics(
        run_id=run_id,
        task_id=task_id,
        mode=mode,
        retrieval_mode=retrieval_mode,
        model=model,
        resolved=False,
        failure_mode=FailureMode.PROVIDER_ERROR,
        latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        error=error,
    )
    if active_store is not None:
        active_store.save_run(metrics)
    return metrics


async def _verify_final_workspace(
    workspace: Path,
    test_command: str,
    timeout_sec: int,
    active_sandbox: SandboxBackend,
    tracer: RunTracer,
    outcome_failure: FailureMode,
) -> tuple[bool, FailureMode, str]:
    async with tracer.span("stage.final_verification", stage="verifier") as v_span:
        final_test = await active_sandbox.run_command(
            workspace=workspace,
            command=test_command,
            timeout_sec=timeout_sec,
        )
        resolved = final_test.exit_code == 0 and not final_test.timed_out
        if resolved:
            return True, FailureMode.NONE, final_test.combined_output
        fail_mode = (
            FailureMode.SANDBOX_TIMEOUT
            if final_test.timed_out
            else (
                outcome_failure
                if outcome_failure != FailureMode.NONE
                else FailureMode.TEST_FAILURE
            )
        )
        v_span.mark_failure(fail_mode, final_test.combined_output[:300])
        return False, fail_mode, final_test.combined_output


async def run_workspace_task(
    workspace: Path,
    issue_description: str,
    task_id: str = "custom-task",
    test_command: str = "pytest -q",
    mode: AgentMode = AgentMode.MULTI_AGENT,
    retrieval_mode: RetrievalMode | None = None,
    provider: LLMProvider | None = None,
    sandbox: SandboxBackend | None = None,
    store: TelemetryStore | None = None,
    approval_broker: ApprovalBroker | None = None,
    settings: ForgeSettings | None = None,
    run_id: str | None = None,
    event_sink: Callable[[dict[str, Any]], None] | None = None,
    persist: bool = True,
    enable_reflexion_memory: bool = False,
    memory_db_path: Path | None = None,
    rag_bench_client: RagBenchClient | None = None,
) -> tuple[RunMetrics, list[SpanRecord]]:
    """Run an agent pipeline on a workspace directory and verify final tests in sandbox."""
    cfg = settings or get_settings()
    eff_issue_description, active_memory = _apply_reflexion_memory(
        issue_description, task_id, enable_reflexion_memory, memory_db_path, cfg
    )
    actual_run_id = run_id or f"run_{uuid.uuid4().hex[:10]}"
    default_ret, enable_critic = _mode_defaults(mode)
    eff_retrieval = retrieval_mode or default_ret

    active_provider = provider or build_provider(cfg)
    active_sandbox = sandbox or build_sandbox(cfg.sandbox_backend, cfg.docker_image)
    active_store = (
        store if store is not None else (TelemetryStore(cfg.db_path) if persist else None)
    )
    broker = approval_broker or ApprovalBroker(
        ApprovalPolicy(
            require_hitl=cfg.require_hitl,
            line_threshold=cfg.hitl_line_threshold,
        )
    )
    tracer = RunTracer(
        run_id=actual_run_id,
        store=active_store,
        jsonl_path=cfg.trace_jsonl_path if persist else None,
        event_sink=event_sink,
        otlp_endpoint=cfg.otlp_endpoint,
    )

    started = time.perf_counter()
    active_rag_bench = (
        rag_bench_client if rag_bench_client is not None else RagBenchClient.from_settings(cfg)
    )
    tools = ToolRegistry(
        run_id=actual_run_id,
        workspace=workspace,
        retriever=HybridCodeRetriever(workspace),
        retrieval_mode=eff_retrieval,
        sandbox=active_sandbox,
        approval_broker=broker,
        tracer=tracer,
        timeout_sec=cfg.sandbox_timeout_sec,
        rag_bench_client=active_rag_bench,
    )

    async with tracer.span(
        f"run.{mode.value}",
        stage="orchestrator",
        attributes={
            "task_id": task_id,
            "agent.mode": mode.value,
            "retrieval.mode": eff_retrieval.value,
            "llm.model": active_provider.model,
        },
    ) as root_span:
        baseline_files = _snapshot_baseline_files(workspace, mode, broker)
        try:
            outcome, swarm_files, swarm_diff = await _dispatch_agent_mode(
                mode=mode,
                workspace=workspace,
                eff_issue_description=eff_issue_description,
                test_command=test_command,
                active_provider=active_provider,
                active_sandbox=active_sandbox,
                tools=tools,
                tracer=tracer,
                cfg=cfg,
                eff_retrieval=eff_retrieval,
                enable_critic=enable_critic,
            )
            swarm_files, swarm_diff = await _enforce_swarm_hitl(
                mode=mode,
                workspace=workspace,
                run_id=actual_run_id,
                broker=broker,
                outcome=outcome,
                swarm_files=swarm_files,
                swarm_diff=swarm_diff,
                baseline_files=baseline_files,
            )
        except Exception as exc:
            root_span.mark_failure(FailureMode.PROVIDER_ERROR, str(exc))
            spans = tracer.flush()
            metrics = _build_provider_error_metrics(
                actual_run_id, task_id, mode, eff_retrieval,
                active_provider.model, started, str(exc), active_store,
            )
            return metrics, spans

        resolved, fail_mode, final_output = await _verify_final_workspace(
            workspace, test_command, cfg.sandbox_timeout_sec,
            active_sandbox, tracer, outcome.failure_mode,
        )
        root_span.set_attribute("forge.resolved", resolved)
        root_span.record_llm(active_provider.model, outcome.usage, outcome.cost_usd)

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    spans = tracer.flush()
    metrics = RunMetrics(
        run_id=actual_run_id,
        task_id=task_id,
        mode=mode,
        retrieval_mode=eff_retrieval,
        model=active_provider.model,
        resolved=resolved,
        failure_mode=fail_mode,
        usage=outcome.usage,
        cost_usd=outcome.cost_usd,
        latency_ms=elapsed_ms,
        steps=outcome.steps,
        repairs=outcome.repairs,
        files_modified=swarm_files if swarm_files is not None else sorted(tools.modified_files),
        diff=swarm_diff if swarm_diff is not None else tools.build_cumulative_diff(),
        final_summary=outcome.summary,
        test_output=final_output,
        error=outcome.error,
    )
    if active_store is not None:
        active_store.save_run(metrics)
    _record_memory_lesson(active_memory, task_id, mode, issue_description, metrics, fail_mode)
    tracer.emit_event("run_complete", {"resolved": resolved, "failure_mode": fail_mode.value})
    return metrics, spans


async def run_benchmark_task(
    task: BenchmarkTask,
    mode: AgentMode = AgentMode.MULTI_AGENT,
    retrieval_mode: RetrievalMode | None = None,
    provider: LLMProvider | None = None,
    sandbox: SandboxBackend | None = None,
    store: TelemetryStore | None = None,
    approval_broker: ApprovalBroker | None = None,
    settings: ForgeSettings | None = None,
    keep_workspace: bool = False,
) -> tuple[RunMetrics, list[SpanRecord]]:
    """Materialize a BenchmarkTask into an isolated temp directory and run it."""
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"forge_{task.task_id}_"))
    try:
        materialize_task_workspace(task, tmp_dir)
        return await run_workspace_task(
            workspace=tmp_dir,
            issue_description=f"{task.title}\n\n{task.description}",
            task_id=task.task_id,
            test_command=task.test_command,
            mode=mode,
            retrieval_mode=retrieval_mode,
            provider=provider,
            sandbox=sandbox,
            store=store,
            approval_broker=approval_broker,
            settings=settings,
        )
    finally:
        if not keep_workspace:
            shutil.rmtree(tmp_dir, ignore_errors=True)

"""Tests for multi-agent execution, OpenTelemetry span persistence, and HITL gates."""

from __future__ import annotations

from pathlib import Path

import pytest

from forge_agent.agents.orchestrator import run_benchmark_task
from forge_agent.core.config import ForgeSettings
from forge_agent.core.models import AgentMode, ApprovalDecision, ApprovalRequest, FailureMode
from forge_agent.evals.tasks import get_builtin_tasks
from forge_agent.observability.store import TelemetryStore
from forge_agent.sandbox.hitl import ApprovalBroker, ApprovalPolicy


@pytest.mark.asyncio
async def test_multi_agent_resolves_critic_task_and_persists_spans(tmp_path: Path) -> None:
    tasks = {t.task_id: t for t in get_builtin_tasks()}
    cfg = ForgeSettings(
        db_path=tmp_path / "forge.db",
        trace_jsonl_path=tmp_path / "traces.jsonl",
    )
    store = TelemetryStore(cfg.db_path)

    metrics, spans = await run_benchmark_task(
        task=tasks["task_08_currency_ledger"],
        mode=AgentMode.MULTI_AGENT,
        store=store,
        settings=cfg,
    )
    assert metrics.resolved is True
    assert metrics.failure_mode == FailureMode.NONE
    assert metrics.repairs >= 1
    assert "pkg/splitter.py" in metrics.files_modified
    assert len(spans) >= 4
    assert (tmp_path / "traces.jsonl").exists()

    loaded = store.get_run(metrics.run_id)
    assert loaded is not None and loaded.resolved is True
    assert len(store.get_spans(metrics.run_id)) == len(spans)


@pytest.mark.asyncio
async def test_hitl_approval_and_rejection(tmp_path: Path) -> None:
    tasks = {t.task_id: t for t in get_builtin_tasks()}
    cfg = ForgeSettings(
        db_path=tmp_path / "hitl.db",
        trace_jsonl_path=tmp_path / "hitl_traces.jsonl",
    )

    async def _reject(req: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision(
            request_id=req.request_id,
            approved=False,
            reviewer="test",
            comment="Manual rejection test",
        )

    reject_broker = ApprovalBroker(
        policy=ApprovalPolicy(require_hitl=True, line_threshold=1),
        auto_handler=_reject,
    )
    rejected_metrics, _ = await run_benchmark_task(
        task=tasks["task_01_pagination"],
        mode=AgentMode.MULTI_AGENT,
        approval_broker=reject_broker,
        settings=cfg,
    )
    assert rejected_metrics.resolved is False
    assert rejected_metrics.failure_mode == FailureMode.HITL_REJECTED

    async def _approve(req: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision(
            request_id=req.request_id,
            approved=True,
            reviewer="test",
            comment="Looks clean",
        )

    approve_broker = ApprovalBroker(
        policy=ApprovalPolicy(require_hitl=True, line_threshold=1),
        auto_handler=_approve,
    )
    approved_metrics, _ = await run_benchmark_task(
        task=tasks["task_01_pagination"],
        mode=AgentMode.MULTI_AGENT,
        approval_broker=approve_broker,
        settings=cfg,
    )
    assert approved_metrics.resolved is True

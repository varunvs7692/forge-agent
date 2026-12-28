"""Tests verifying benchmark baselines, 4-arm ablation deltas, SWE-bench loader, and FastAPI."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import httpx
import pytest

from forge_agent.agents.orchestrator import materialize_task_workspace
from forge_agent.api.app import create_app
from forge_agent.core.config import ForgeSettings
from forge_agent.evals.runner import render_ablation_markdown, run_ablation_study
from forge_agent.evals.swebench import load_swebench_jsonl
from forge_agent.evals.tasks import get_builtin_tasks
from forge_agent.sandbox.runner import LocalWorktreeSandbox


@pytest.mark.asyncio
async def test_all_builtin_tasks_fail_before_patching() -> None:
    sandbox = LocalWorktreeSandbox()
    tasks = get_builtin_tasks()
    assert len(tasks) == 12
    for task in tasks:
        tmp = Path(tempfile.mkdtemp(prefix=f"baseline_{task.task_id}_"))
        try:
            materialize_task_workspace(task, tmp)
            res = await sandbox.run_command(tmp, task.test_command, timeout_sec=15)
            assert res.exit_code != 0, f"Task {task.task_id} unexpectedly passed unpatched!"
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


@pytest.mark.asyncio
async def test_ablation_study_shows_critic_lift(tmp_path: Path) -> None:
    cfg = ForgeSettings(
        db_path=tmp_path / "ablate.db",
        trace_jsonl_path=tmp_path / "ablate_traces.jsonl",
    )
    tasks = get_builtin_tasks()
    report = await run_ablation_study(tasks=tasks, settings=cfg, concurrency=4)
    assert len(report.arms) == 4

    by_mode = {a.mode.value: a for a in report.arms}
    full = by_mode["multi_agent"]
    no_critic = by_mode["multi_agent_no_critic"]
    single = by_mode["single_agent"]

    assert full.resolved_tasks == 12
    assert full.pass_rate == 1.0
    assert full.pass_rate > no_critic.pass_rate
    assert full.pass_rate > single.pass_rate

    md = render_ablation_markdown(report)
    assert "Multi-Agent Full (Hybrid + Critic)" in md
    assert "100.0%" in md


def test_load_swebench_jsonl(tmp_path: Path) -> None:
    jsonl = tmp_path / "lite.jsonl"
    jsonl.write_text(
        json.dumps(
            {
                "instance_id": "django__django-12345",
                "repo": "django/django",
                "problem_statement": "QuerySet.filter fails on empty Q object.",
                "base_commit": "abc123",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    tasks = load_swebench_jsonl(jsonl, limit=5)
    assert len(tasks) == 1
    assert tasks[0].task_id == "django__django-12345"


@pytest.mark.asyncio
async def test_fastapi_endpoints(tmp_path: Path) -> None:
    cfg = ForgeSettings(
        db_path=tmp_path / "api.db",
        trace_jsonl_path=tmp_path / "api_traces.jsonl",
    )
    app = create_app(cfg)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        tasks = await client.get("/api/tasks")
        assert tasks.status_code == 200
        assert len(tasks.json()) == 12

        ablate = await client.post("/api/benchmarks/ablate", json={"limit": 3, "concurrency": 2})
        assert ablate.status_code == 200
        assert len(ablate.json()["report"]["arms"]) == 4

        latest = await client.get("/api/benchmarks/latest")
        assert latest.status_code == 200
        assert latest.json()["report"] is not None


@pytest.mark.asyncio
async def test_app_state_cleans_up_on_pre_start_cancellation(tmp_path: Path) -> None:
    import asyncio

    from forge_agent.api.app import StartRunRequest, _AppState

    cfg = ForgeSettings(db_path=tmp_path / "cancel.db")
    state = _AppState(cfg=cfg, rag_bench_client=None)
    resp = await state.start_run(StartRunRequest(task_id="task_08_currency_ledger"))
    run_id = resp["run_id"]
    await state.stream_run_events(run_id)
    assert run_id in state.active_runs
    assert run_id in state.active_brokers
    assert run_id in state.run_queues

    tasks = list(state.background_tasks)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)

    assert run_id not in state.active_runs
    assert run_id not in state.active_brokers
    assert run_id not in state.run_queues
    assert len(state.run_history[run_id]) >= 1
    assert state.run_history[run_id][-1]["type"] == "error"

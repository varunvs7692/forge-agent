"""Tests for Forge Agent MCP Server tools and Best-of-N parallel verification swarm."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from forge_agent.agents.orchestrator import run_benchmark_task
from forge_agent.core.config import ForgeSettings
from forge_agent.core.models import AgentMode
from forge_agent.evals.tasks import get_builtin_tasks
from forge_agent.mcp_server import build_mcp_server


def _extract_mcp_text(result: object) -> str:
    if isinstance(result, tuple):
        content_list = result[0]
        return str(content_list[0].text)
    if isinstance(result, list):
        return str(result[0].text)
    return str(result)


@pytest.mark.asyncio
async def test_mcp_server_lists_and_runs_sandbox_tools(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b\n",
        encoding="utf-8",
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_math.py").write_text(
        "from pkg.math_ops import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    server = build_mcp_server()
    tools = await server.list_tools()
    tool_names = {t.name for t in tools}
    assert {
        "forge_repo_map",
        "forge_hybrid_search",
        "forge_safe_read",
        "forge_verify_patch",
    }.issubset(tool_names)

    # Verify guardrail blocks .env traversal over MCP
    blocked_res = await server.call_tool(
        "forge_safe_read",
        {"workspace_path": str(tmp_path), "rel_path": "../../.env"},
    )
    blocked_text = _extract_mcp_text(blocked_res)
    assert "blocked" in blocked_text

    # Non-destructive patch verification in isolated copy
    verify_res = await server.call_tool(
        "forge_verify_patch",
        {
            "workspace_path": str(tmp_path),
            "rel_path": "pkg/math_ops.py",
            "search": "return a - b",
            "replace": "return a + b",
        },
    )
    payload = json.loads(_extract_mcp_text(verify_res))
    assert payload["verified"] is True
    # Original source workspace remains untouched by dry-run verification
    assert "return a - b" in (tmp_path / "pkg" / "math_ops.py").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_best_of_n_swarm_selects_verified_patch(tmp_path: Path) -> None:
    tasks = {t.task_id: t for t in get_builtin_tasks()}
    cfg = ForgeSettings(
        db_path=tmp_path / "swarm.db",
        trace_jsonl_path=tmp_path / "swarm_traces.jsonl",
    )
    metrics, spans = await run_benchmark_task(
        task=tasks["task_08_currency_ledger"],
        mode=AgentMode.BEST_OF_N,
        settings=cfg,
    )
    assert metrics.resolved is True
    assert "Best-of-3 winner" in metrics.final_summary
    assert any(s.stage == "swarm" for s in spans)

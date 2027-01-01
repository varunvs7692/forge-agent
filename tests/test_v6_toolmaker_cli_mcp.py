"""Tests for v6 standalone developer CLI commands, audit scorecard, and polyglot MCP tools."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from forge_agent import __version__
from forge_agent.cli import app
from forge_agent.mcp_server import build_mcp_server
from forge_agent.toolkit import (
    audit_workspace,
    generate_mcp_client_config,
    locate_relevant_files,
)


def _extract_mcp_text(result: object) -> str:
    content = getattr(result, "content", None)
    if isinstance(content, list) and content:
        return str(getattr(content[0], "text", content[0]))
    if isinstance(result, tuple):
        content_list = result[0]
        return str(content_list[0].text)
    if isinstance(result, list):
        return str(result[0].text)
    return str(result)


def test_locate_and_audit_workspace_detects_security_and_ast_issues(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "clean.py").write_text(
        "def add_numbers(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    fake_tok = "ghp_" + "AbCdEf0123456789GhIjKlMn"
    (tmp_path / "pkg" / "risky.py").write_text(
        "import subprocess\n"
        f'SECRET = "{fake_tok}"\n'
        "def run_cmd(cmd: str, cache: list[str] = []) -> None:\n"
        "    try:\n"
        "        subprocess.run(cmd, shell=True, check=False)\n"
        "    except:\n"
        "        pass\n",
        encoding="utf-8",
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_ignore.py").write_text(
        "import os\ndef bad():\n    os.system('echo hi')\n",
        encoding="utf-8",
    )

    hits = locate_relevant_files(tmp_path, "subprocess shell run_cmd", top_k=3)
    assert hits
    assert hits[0]["path"] == "pkg/risky.py"

    report = audit_workspace(tmp_path, include_tests=False)
    rules = {f.rule for f in report.findings}
    assert report.files_scanned == 2
    assert report.high_risk_count >= 2
    expected_rules = {
        "hardcoded_secret",
        "shell_injection_risk",
        "bare_except_clause",
        "mutable_default_arg",
    }
    assert expected_rules <= rules
    assert all(not f.path.startswith("tests/") for f in report.findings)


def test_cli_locate_audit_version_and_mcp_config(tmp_path: Path) -> None:
    (tmp_path / "clean_mod.py").write_text(
        "def multiply(x: int, y: int) -> int:\n    return x * y\n",
        encoding="utf-8",
    )
    runner = CliRunner()

    ver_res = runner.invoke(app, ["--version"])
    assert ver_res.exit_code == 0
    assert __version__ in ver_res.stdout

    loc_res = runner.invoke(app, ["locate", "multiply integers", str(tmp_path), "--json"])
    assert loc_res.exit_code == 0
    loc_data = json.loads(loc_res.stdout)
    assert loc_data[0]["path"] == "clean_mod.py"

    clean_audit = runner.invoke(app, ["audit", str(tmp_path), "--strict", "--json"])
    assert clean_audit.exit_code == 0
    assert json.loads(clean_audit.stdout)["high_risk_count"] == 0

    (tmp_path / "unsafe_mod.py").write_text(
        "import os\ndef danger(x: str) -> None:\n    os.system(x)\n",
        encoding="utf-8",
    )
    strict_fail = runner.invoke(app, ["audit", str(tmp_path), "--strict", "--json"])
    assert strict_fail.exit_code == 1
    assert json.loads(strict_fail.stdout)["high_risk_count"] >= 1

    vs_res = runner.invoke(app, ["mcp-config", "--client", "vscode", "--runner", "forge"])
    assert vs_res.exit_code == 0
    vs_json = json.loads(vs_res.stdout)
    assert vs_json["vscode"]["servers"]["forge-agent"]["type"] == "stdio"
    assert vs_json["vscode"]["servers"]["forge-agent"]["command"] == "forge"

    all_cfg = generate_mcp_client_config(client="all", runner="uvx")
    assert {"claude_desktop", "cursor", "antigravity", "vscode"} == set(all_cfg.keys())


@pytest.mark.asyncio
async def test_mcp_polyglot_map_and_code_audit_tools(tmp_path: Path) -> None:
    (tmp_path / "service.py").write_text(
        "def fetch_status() -> dict[str, bool]:\n    return {'ok': True}\n",
        encoding="utf-8",
    )
    (tmp_path / "widget.ts").write_text(
        "import { fetch_status } from './service';\nexport function renderWidget(): void {}\n",
        encoding="utf-8",
    )

    server = build_mcp_server()
    tools = await server.list_tools()
    tool_names = {t.name for t in tools}
    assert {"forge_polyglot_map", "forge_code_audit"} <= tool_names

    map_raw = await server.call_tool(
        "forge_polyglot_map",
        {"workspace_path": str(tmp_path), "top_k": 5},
    )
    map_data = json.loads(_extract_mcp_text(map_raw))
    assert "python" in map_data["languages"]
    assert "typescript" in map_data["languages"]
    assert map_data["files_indexed"] == 2

    audit_raw = await server.call_tool(
        "forge_code_audit",
        {"workspace_path": str(tmp_path)},
    )
    audit_data = json.loads(_extract_mcp_text(audit_raw))
    assert audit_data["high_risk_count"] == 0
    assert audit_data["files_scanned"] == 2


@pytest.mark.asyncio
async def test_api_polyglot_map_relative_path_and_mcts_hitl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from forge_agent.agents.orchestrator import run_benchmark_task
    from forge_agent.api.app import create_app
    from forge_agent.core.config import ForgeSettings
    from forge_agent.core.models import (
        AgentMode,
        ApprovalDecision,
        ApprovalRequest,
        FailureMode,
    )
    from forge_agent.evals.tasks import get_builtin_tasks
    from forge_agent.sandbox.hitl import ApprovalBroker, ApprovalPolicy

    monkeypatch.chdir(tmp_path)
    (tmp_path / "demo.py").write_text("def ping() -> int:\n    return 1\n", encoding="utf-8")

    client = TestClient(create_app(ForgeSettings(db_path=tmp_path / "forge.db")))
    resp = client.get("/api/polyglot-map")
    assert resp.status_code == 200
    assert resp.json()["files_indexed"] == 1

    async def _reject(req: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision(
            request_id=req.request_id,
            approved=False,
            reviewer="test",
            comment="No swarm edits without review",
        )

    rejected_broker = ApprovalBroker(
        policy=ApprovalPolicy(require_hitl=True, line_threshold=1),
        auto_handler=_reject,
    )
    task = get_builtin_tasks()[0]
    metrics, _ = await run_benchmark_task(
        task=task,
        mode=AgentMode.MCTS_TREE_SEARCH,
        approval_broker=rejected_broker,
        settings=ForgeSettings(db_path=tmp_path / "hitl.db"),
    )
    assert metrics.resolved is False
    assert metrics.failure_mode == FailureMode.HITL_REJECTED
    assert metrics.diff == ""

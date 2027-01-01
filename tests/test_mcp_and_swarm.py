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
    content = getattr(result, "content", None)
    if isinstance(content, list) and content:
        return str(content[0].text)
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


@pytest.mark.asyncio
async def test_mcp_root_confinement_blocks_traversal_and_allows_subworkspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed_root = tmp_path / "allowed"
    sub_ws = allowed_root / "project"
    outside_ws = tmp_path / "outside"
    (sub_ws / "pkg").mkdir(parents=True)
    (sub_ws / "pkg" / "mod.py").write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")
    (sub_ws / "tests").mkdir()
    (sub_ws / "tests" / "test_mod.py").write_text(
        "from pkg.mod import ok\n\ndef test_ok():\n    assert ok() == 1\n",
        encoding="utf-8",
    )
    outside_ws.mkdir()
    (outside_ws / "secret.py").write_text("TOKEN = 'nope'\n", encoding="utf-8")

    monkeypatch.setenv("FORGE_MCP_ROOT", str(allowed_root))
    monkeypatch.delenv("FORGE_WORKSPACE_ROOT", raising=False)
    server = build_mcp_server()

    # All 7 MCP tools must block escaping workspaces
    calls: list[tuple[str, dict[str, object]]] = [
        ("forge_repo_map", {"workspace_path": str(outside_ws)}),
        ("forge_impact_analysis", {"workspace_path": str(outside_ws), "symbol_name": "ok"}),
        ("forge_hybrid_search", {"workspace_path": str(outside_ws), "query": "token"}),
        ("forge_polyglot_map", {"workspace_path": str(outside_ws)}),
        ("forge_code_audit", {"workspace_path": str(outside_ws)}),
        ("forge_safe_read", {"workspace_path": str(outside_ws), "rel_path": "secret.py"}),
        (
            "forge_verify_patch",
            {
                "workspace_path": str(outside_ws),
                "rel_path": "secret.py",
                "search": "nope",
                "replace": "yup",
            },
        ),
    ]
    for tool_name, args in calls:
        res = await server.call_tool(tool_name, args)
        payload = json.loads(_extract_mcp_text(res))
        assert payload.get("blocked") is True, f"{tool_name} failed to block {args}"

    # Traversal via relative path and NUL byte must also be blocked
    rel_escape = await server.call_tool(
        "forge_repo_map", {"workspace_path": "../outside"}
    )
    assert json.loads(_extract_mcp_text(rel_escape)).get("blocked") is True

    nul_res = await server.call_tool(
        "forge_safe_read", {"workspace_path": f"{sub_ws}\x00evil", "rel_path": "pkg/mod.py"}
    )
    assert json.loads(_extract_mcp_text(nul_res)).get("blocked") is True

    # Valid sub-workspace (absolute and relative to FORGE_MCP_ROOT) is allowed
    ok_abs = await server.call_tool(
        "forge_safe_read", {"workspace_path": str(sub_ws), "rel_path": "pkg/mod.py"}
    )
    assert "def ok()" in _extract_mcp_text(ok_abs)

    ok_rel = await server.call_tool(
        "forge_polyglot_map", {"workspace_path": "project", "top_k": 5}
    )
    ok_rel_data = json.loads(_extract_mcp_text(ok_rel))
    assert ok_rel_data["files_indexed"] == 2

    # FORGE_WORKSPACE_ROOT fallback also enforces confinement
    monkeypatch.delenv("FORGE_MCP_ROOT", raising=False)
    monkeypatch.setenv("FORGE_WORKSPACE_ROOT", str(allowed_root))
    ws_blocked = await server.call_tool(
        "forge_code_audit", {"workspace_path": str(outside_ws)}
    )
    assert json.loads(_extract_mcp_text(ws_blocked)).get("blocked") is True


@pytest.mark.asyncio
async def test_mcp_verify_patch_blocks_escaping_symlink_and_bad_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    (ws / "app.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n", "utf-8")
    (outside / "leak.txt").write_text("sensitive\n", encoding="utf-8")

    # Command chaining must be blocked before copying workspace
    monkeypatch.setenv("FORGE_MCP_ROOT", str(ws))
    server = build_mcp_server()
    bad_cmd = await server.call_tool(
        "forge_verify_patch",
        {
            "workspace_path": str(ws),
            "rel_path": "app.py",
            "search": "return a - b",
            "replace": "return a + b",
            "test_command": "pytest -q && echo pwned",
        },
    )
    assert json.loads(_extract_mcp_text(bad_cmd)).get("blocked") is True

    # Escaping symlink check (mocked if OS disallows unprivileged symlink creation)
    from forge_agent.mcp_server import _check_workspace_symlinks
    from forge_agent.sandbox.guardrails import GuardrailViolation

    symlink_path = ws / "escape_link"
    created_real_symlink = False
    try:
        symlink_path.symlink_to(outside / "leak.txt")
        created_real_symlink = True
    except OSError:
        real_is_symlink = Path.is_symlink
        real_resolve = Path.resolve

        def _fake_is_symlink(self: Path) -> bool:
            if self == ws / "fake_escape":
                return True
            return real_is_symlink(self)

        def _fake_resolve(self: Path, strict: bool = False) -> Path:
            if self == ws / "fake_escape":
                return (outside / "leak.txt").resolve()
            return real_resolve(self, strict=strict)

        (ws / "fake_escape").write_text("", encoding="utf-8")
        monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)
        monkeypatch.setattr(Path, "resolve", _fake_resolve)

    with pytest.raises(GuardrailViolation, match="Symlink escapes"):
        _check_workspace_symlinks(ws)

    escaped_res = await server.call_tool(
        "forge_verify_patch",
        {
            "workspace_path": str(ws),
            "rel_path": "app.py",
            "search": "return a - b",
            "replace": "return a + b",
        },
    )
    escaped_payload = json.loads(_extract_mcp_text(escaped_res))
    assert escaped_payload["verified"] is False
    assert escaped_payload["blocked"] is True
    assert "Symlink escapes" in escaped_payload["reason"]
    if created_real_symlink:
        symlink_path.unlink()


@pytest.mark.asyncio
async def test_api_rejects_nul_path_and_does_not_leak_broker(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from forge_agent.api.app import create_app

    app = create_app(
        ForgeSettings(
            db_path=tmp_path / "api_sec.db",
            allowed_workspace_root=tmp_path,
        )
    )
    client = TestClient(app)

    res_nul = client.get("/api/polyglot-map", params={"workspace_path": "sub\x00evil"})
    assert res_nul.status_code == 400

    res_ssh = client.post("/api/runs", json={"workspace_path": "~/.ssh"})
    assert res_ssh.status_code == 403
    assert client.get("/api/approvals").json() == []

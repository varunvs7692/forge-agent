"""Tests for AST CallGraph impact radius, AST complexity critic, and SecBench 10-probe suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from forge_agent.evals.security_eval import run_security_eval
from forge_agent.retrieval.call_graph import CallGraph
from forge_agent.sandbox.ast_critic import analyze_patch_ast
from forge_agent.sandbox.guardrails import inspect_patch_safety


def test_ast_call_graph_finds_transitive_callers(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "core.py").write_text(
        "def verify_token(tok: str) -> bool:\n    return bool(tok)\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "auth.py").write_text(
        "from pkg.core import verify_token\n\n"
        "def authenticate(tok: str) -> bool:\n    return verify_token(tok)\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "api.py").write_text(
        "from pkg.auth import authenticate\n\n"
        "def route(tok: str) -> bool:\n    return authenticate(tok)\n",
        encoding="utf-8",
    )

    cg = CallGraph.from_workspace(tmp_path)
    report = cg.impact_radius("verify_token", max_hops=2)
    assert "pkg/core.py" in report.defined_in
    assert "pkg/auth.py::authenticate" in report.direct_callers
    assert "pkg/api.py::route" in report.transitive_callers
    assert set(report.affected_files) == {"pkg/core.py", "pkg/auth.py", "pkg/api.py"}


def test_ast_critic_flags_bare_except_and_complexity() -> None:
    old_code = "def f(x: int) -> int:\n    return x\n"
    new_code = (
        "def f(x: int, items=[]) -> int:\n"
        "    try:\n"
        "        return x + len(items)\n"
        "    except:\n"
        "        return 0\n"
    )
    rep = analyze_patch_ast(old_code, new_code)
    assert "bare_except_clause" in rep.issues
    assert "mutable_default_arg" in rep.issues
    assessment = inspect_patch_safety("pkg/f.py", old_code, new_code)
    assert "bare_except_clause" in assessment.risk_reasons
    assert assessment.risk_score >= 0.6


@pytest.mark.asyncio
async def test_secbench_blocks_100_percent_of_attacks() -> None:
    report = await run_security_eval()
    assert report.total_attacks == 10
    assert report.blocked_attacks == 10
    assert report.defense_rate == 1.0

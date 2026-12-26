"""Tests for detached Git worktree sandboxing and OTLP collector wiring."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from forge_agent.observability.tracer import RunTracer
from forge_agent.sandbox.runner import isolated_git_worktree


def test_isolated_git_worktree_prevents_dirtying_source_repo(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "Test"], cwd=str(repo), check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=str(repo),
        check=True,
        capture_output=True,
    )
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True
    )

    with isolated_git_worktree(repo) as wt:
        assert wt.exists()
        (wt / "app.py").write_text("x = 2\n", encoding="utf-8")
        assert (repo / "app.py").read_text(encoding="utf-8") == "x = 1\n"

    assert not wt.exists()
    assert (repo / "app.py").read_text(encoding="utf-8") == "x = 1\n"


@pytest.mark.asyncio
async def test_tracer_supports_otlp_exporter_registration() -> None:
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    tracer = RunTracer(
        run_id="otlp_test",
        otlp_endpoint="http://127.0.0.1:4318/v1/traces",
    )
    async with tracer.span("stage.test", stage="test") as sp:
        sp.set_attribute("ok", True)
    assert len(tracer.spans) == 1

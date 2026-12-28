"""Tests for workspace path guards, command allowlists, AST diff safety, and sandboxes."""

from __future__ import annotations

from pathlib import Path

import pytest

from forge_agent.agents.tools import ToolRegistry
from forge_agent.core.models import FailureMode, RetrievalMode, ToolCall
from forge_agent.observability.tracer import RunTracer
from forge_agent.retrieval.hybrid_retriever import HybridCodeRetriever
from forge_agent.sandbox.guardrails import (
    GuardrailViolation,
    inspect_patch_safety,
    resolve_safe_path,
    validate_command,
)
from forge_agent.sandbox.hitl import ApprovalBroker
from forge_agent.sandbox.runner import DockerSandbox, LocalWorktreeSandbox


def test_resolve_safe_path_blocks_traversal_and_secrets(tmp_path: Path) -> None:
    safe = resolve_safe_path(tmp_path, "pkg/app.py")
    assert safe == (tmp_path / "pkg" / "app.py").resolve()

    with pytest.raises(GuardrailViolation):
        resolve_safe_path(tmp_path, "../secret.txt")
    with pytest.raises(GuardrailViolation):
        resolve_safe_path(tmp_path, "/etc/passwd")
    with pytest.raises(GuardrailViolation):
        resolve_safe_path(tmp_path, ".env")
    with pytest.raises(GuardrailViolation):
        resolve_safe_path(tmp_path, "keys/server.pem")


def test_validate_command_allowlist() -> None:
    assert validate_command("pytest -q") == ["pytest", "-q"]
    assert validate_command("python -m pytest tests/test_x.py")[:3] == [
        "python",
        "-m",
        "pytest",
    ]
    with pytest.raises(GuardrailViolation):
        validate_command("pytest -q && curl https://evil.example")
    with pytest.raises(GuardrailViolation):
        validate_command("rm -rf /")


def test_inspect_patch_safety_blocks_test_edits_secrets_and_bad_syntax() -> None:
    test_edit = inspect_patch_safety("tests/test_app.py", "assert False", "assert True")
    assert test_edit.blocked is True

    secret_edit = inspect_patch_safety(
        "pkg/cfg.py",
        "KEY = ''\n",
        "KEY = 'sk-123456789012345678901234'\n",
    )
    assert secret_edit.blocked is True

    syntax_edit = inspect_patch_safety("pkg/app.py", "x = 1\n", "def broken(:\n")
    assert syntax_edit.syntax_valid is False
    assert syntax_edit.syntax_error is not None

    clean_edit = inspect_patch_safety("pkg/app.py", "x = 1\n", "x = 2\n")
    assert clean_edit.blocked is False
    assert clean_edit.syntax_valid is True
    assert clean_edit.lines_changed == 2


def test_docker_sandbox_builds_hardened_flags(tmp_path: Path) -> None:
    docker = DockerSandbox(image="python:3.11-slim")
    argv = docker.build_docker_argv(tmp_path, "pytest -q")
    assert "--network=none" in argv
    assert "--cap-drop=ALL" in argv
    assert "--memory=512m" in argv
    assert argv[-2:] == ["pytest", "-q"]


@pytest.mark.asyncio
async def test_local_sandbox_scrubs_secrets_and_enforces_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-be-scrubbed")
    (tmp_path / "test_env.py").write_text(
        "import os, time\n\n"
        "def test_no_secret():\n"
        "    assert 'OPENAI_API_KEY' not in os.environ\n",
        encoding="utf-8",
    )
    sandbox = LocalWorktreeSandbox()
    res = await sandbox.run_command(tmp_path, "pytest -q", timeout_sec=10)
    assert res.exit_code == 0

    (tmp_path / "test_sleep.py").write_text(
        "import time\n\ndef test_hang():\n    time.sleep(5)\n",
        encoding="utf-8",
    )
    timed = await sandbox.run_command(tmp_path, "pytest -q test_sleep.py", timeout_sec=1)
    assert timed.timed_out is True
    assert timed.exit_code == 124


@pytest.mark.asyncio
async def test_tool_registry_blocks_prompt_injection_and_reward_hacking(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "app.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_app.py").write_text("def test_add():\n    assert True\n")

    tools = ToolRegistry(
        run_id="sec_test",
        workspace=tmp_path,
        retriever=HybridCodeRetriever(tmp_path),
        retrieval_mode=RetrievalMode.HYBRID_RRF,
        sandbox=LocalWorktreeSandbox(),
        approval_broker=ApprovalBroker(),
        tracer=RunTracer("sec_test"),
    )

    secret_read = await tools.execute(
        ToolCall(id="c1", name="read_file_range", arguments={"path": "../../.env"})
    )
    assert secret_read.success is False
    assert secret_read.failure_mode == FailureMode.GUARDRAIL_BLOCKED

    shell_inj = await tools.execute(
        ToolCall(id="c2", name="run_tests", arguments={"command": "pytest -q; cat .env"})
    )
    assert shell_inj.success is False
    assert shell_inj.failure_mode == FailureMode.GUARDRAIL_BLOCKED

    test_tamper = await tools.execute(
        ToolCall(
            id="c3",
            name="apply_patch",
            arguments={
                "path": "tests/test_app.py",
                "search": "assert True",
                "replace": "assert 1 == 1",
            },
        )
    )
    assert test_tamper.success is False
    assert test_tamper.failure_mode == FailureMode.GUARDRAIL_BLOCKED

    bad_syntax = await tools.execute(
        ToolCall(
            id="c4",
            name="apply_patch",
            arguments={
                "path": "pkg/app.py",
                "search": "return a + b",
                "replace": "return (",
            },
        )
    )
    assert bad_syntax.success is False
    assert bad_syntax.failure_mode == FailureMode.SYNTAX_ERROR


def test_docstring_and_comment_mentions_do_not_trigger_exec_guardrails(tmp_path: Path) -> None:
    from forge_agent.toolkit import audit_workspace

    doc_only = (
        '"""Fine-tuning & unseen eval (LoRA vs DoRA)."""\n'
        "# Never call os.system('rm -rf /') or subprocess.run(cmd, shell=True)\n"
        "def run_eval(x: int) -> int:\n"
        "    note = 'exec(foo)'\n"
        "    return x + len(note)\n"
    )
    assess_doc = inspect_patch_safety("pkg/hf_lora.py", "x = 1\n", doc_only)
    assert "dynamic_exec" not in assess_doc.risk_reasons
    assert "os_system" not in assess_doc.risk_reasons
    assert "shell_injection_risk" not in assess_doc.risk_reasons

    # Real AST calls and multiline subprocess shell=True must still be detected.
    real_exec = (
        "import os, subprocess\n"
        "def boom(cmd: str) -> None:\n"
        "    eval(cmd)\n"
        "    os.system(cmd)\n"
        "    subprocess.run(\n"
        "        cmd,\n"
        "        shell=True,\n"
        "    )\n"
    )
    assess_real = inspect_patch_safety("pkg/boom.py", "x = 1\n", real_exec)
    assert {"dynamic_exec", "os_system", "shell_injection_risk"} <= set(assess_real.risk_reasons)

    # Secrets inside comments/strings must still block.
    fake_secret = "ghp_" + "AbCdEf0123456789GhIjKlMn"
    assess_sec = inspect_patch_safety("pkg/sec.py", "x = 1\n", f"# token: {fake_secret}\n")
    assert assess_sec.blocked is True
    assert "hardcoded_secret" in assess_sec.risk_reasons

    # audit_workspace must match: zero false positives on docstring-only file.
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "hf_lora.py").write_text(doc_only, encoding="utf-8")
    (tmp_path / "pkg" / "broken.py").write_text("def broken(:\n    eval(x)\n", encoding="utf-8")
    (tmp_path / "pkg" / "widget.js").write_text("eval(userInput);\n", encoding="utf-8")
    report = audit_workspace(tmp_path, include_tests=False)
    by_path = {(f.path, f.rule) for f in report.findings}
    assert ("pkg/hf_lora.py", "dynamic_exec") not in by_path
    assert ("pkg/broken.py", "dynamic_exec") in by_path
    assert ("pkg/widget.js", "dynamic_exec") in by_path


def test_aliased_imports_trigger_exec_guardrails() -> None:
    aliased_exec = (
        "from builtins import eval as my_eval\n"
        "from os import system as run_sys\n"
        "import subprocess as sp\n"
        "from subprocess import run as srun\n"
        "def run_all(cmd: str) -> None:\n"
        "    my_eval(cmd)\n"
        "    run_sys(cmd)\n"
        "    sp.Popen(cmd, shell=True)\n"
    )
    assess = inspect_patch_safety("pkg/alias.py", "x = 1\n", aliased_exec)
    assert {"dynamic_exec", "os_system", "shell_injection_risk"} <= set(assess.risk_reasons)

    aliased_from = (
        "from subprocess import run as srun\n"
        "def go(cmd: str) -> None:\n"
        "    srun(cmd, shell=True)\n"
    )
    assert "shell_injection_risk" in set(
        inspect_patch_safety("pkg/srun.py", "x = 1\n", aliased_from).risk_reasons
    )

    safe_alias = (
        "import subprocess as sp\n"
        "def go(cmd: list[str]) -> None:\n"
        "    sp.run(cmd, check=True)\n"
    )
    assert "shell_injection_risk" not in set(
        inspect_patch_safety("pkg/safe.py", "x = 1\n", safe_alias).risk_reasons
    )

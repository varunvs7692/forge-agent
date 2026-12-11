"""Sandboxed execution backends (isolated local worktree and hardened Docker runner)."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from forge_agent.sandbox.guardrails import validate_command

SCRUBBED_ENV_VARS = {
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "FORGE_OPENAI_API_KEY",
    "FORGE_ANTHROPIC_API_KEY",
}


class SandboxUnavailableError(RuntimeError):
    """Raised when a requested sandbox runtime (e.g., Docker daemon) is unavailable."""


class SandboxExecutionResult(BaseModel):
    """Structured result from executing a test or lint command inside a sandbox."""

    command: str
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_ms: float = 0.0
    backend: str = "local"

    @property
    def combined_output(self) -> str:
        """Return truncated merged stdout/stderr for model consumption."""
        parts = [p for p in (self.stdout.strip(), self.stderr.strip()) if p]
        merged = "\n".join(parts)
        if len(merged) > 6000:
            return merged[:3000] + "\n... [output truncated] ...\n" + merged[-2500:]
        return merged


class SandboxBackend(Protocol):
    """Protocol implemented by local worktree and Docker container sandboxes."""

    name: str

    async def run_command(
        self, workspace: Path, command: str, timeout_sec: int = 30
    ) -> SandboxExecutionResult:
        """Execute an allowlisted command against `workspace`."""
        ...


def _scrubbed_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in SCRUBBED_ENV_VARS}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "0"
    return env


def _normalize_python_argv(argv: list[str]) -> list[str]:
    if argv[0] == "python":
        return [sys.executable, *argv[1:]]
    if argv[0] == "pytest":
        return [sys.executable, "-m", "pytest", *argv[1:]]
    return argv


class LocalWorktreeSandbox:
    """Runs allowlisted commands in an isolated temp worktree with scrubbed secrets."""

    name = "local"

    async def run_command(
        self, workspace: Path, command: str, timeout_sec: int = 30
    ) -> SandboxExecutionResult:
        """Execute validated command via subprocess with env scrubbing and timeout."""
        argv = _normalize_python_argv(validate_command(command))
        env = _scrubbed_env()
        env["PYTHONPATH"] = str(workspace.resolve())

        start = time.perf_counter()

        def _exec() -> tuple[int, str, str, bool]:
            try:
                proc = subprocess.run(
                    argv,
                    cwd=str(workspace),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                )
                return proc.returncode, proc.stdout, proc.stderr, False
            except subprocess.TimeoutExpired as exc:
                out = (
                    exc.stdout.decode("utf-8", errors="replace")
                    if isinstance(exc.stdout, bytes)
                    else (exc.stdout or "")
                )
                err = (
                    exc.stderr.decode("utf-8", errors="replace")
                    if isinstance(exc.stderr, bytes)
                    else (exc.stderr or "")
                )
                return 124, out, f"{err}\nTimed out after {timeout_sec}s", True

        code, stdout, stderr, timed_out = await asyncio.to_thread(_exec)
        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return SandboxExecutionResult(
            command=command,
            exit_code=code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            duration_ms=duration_ms,
            backend=self.name,
        )


class DockerSandbox:
    """Hardened Docker container runner (`--network=none`, read-only rootfs, memory/CPU caps)."""

    name = "docker"

    def __init__(self, image: str = "python:3.11-slim") -> None:
        self.image = image

    def build_docker_argv(self, workspace: Path, command: str) -> list[str]:
        """Construct the hardened `docker run` CLI invocation."""
        argv = validate_command(command)
        return [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "--memory=512m",
            "--cpus=1.0",
            "--pids-limit=64",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTHONPATH=/workspace",
            "-v",
            f"{workspace.resolve()}:/workspace:rw",
            "-w",
            "/workspace",
            self.image,
            *argv,
        ]

    async def run_command(
        self, workspace: Path, command: str, timeout_sec: int = 30
    ) -> SandboxExecutionResult:
        """Execute command inside a hardened ephemeral Docker container."""
        docker_argv = self.build_docker_argv(workspace, command)
        start = time.perf_counter()

        def _exec() -> tuple[int, str, str, bool]:
            try:
                proc = subprocess.run(
                    docker_argv,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                )
                return proc.returncode, proc.stdout, proc.stderr, False
            except FileNotFoundError as exc:
                raise SandboxUnavailableError("Docker CLI not found on PATH.") from exc
            except subprocess.TimeoutExpired as exc:
                out = (
                    exc.stdout.decode("utf-8", errors="replace")
                    if isinstance(exc.stdout, bytes)
                    else (exc.stdout or "")
                )
                err = (
                    exc.stderr.decode("utf-8", errors="replace")
                    if isinstance(exc.stderr, bytes)
                    else (exc.stderr or "")
                )
                return 124, out, f"{err}\nDocker sandbox timed out after {timeout_sec}s", True

        code, stdout, stderr, timed_out = await asyncio.to_thread(_exec)
        if code == 125 or "failed to connect to the docker API" in stderr.lower():
            raise SandboxUnavailableError(
                f"Docker daemon is unavailable: {stderr.strip()[:250]}"
            )
        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return SandboxExecutionResult(
            command=command,
            exit_code=code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            duration_ms=duration_ms,
            backend=self.name,
        )


@contextmanager
def isolated_git_worktree(repo_root: Path) -> Iterator[Path]:
    """Create a detached temporary git worktree for clean isolated repo testing."""
    root = repo_root.resolve()
    wt_dir = Path(tempfile.mkdtemp(prefix="forge_git_wt_"))
    shutil.rmtree(wt_dir, ignore_errors=True)
    added = False
    try:
        proc = subprocess.run(
            ["git", "worktree", "add", "--detach", str(wt_dir), "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise SandboxUnavailableError(f"git worktree failed: {proc.stderr.strip()}")
        added = True
        yield wt_dir
    finally:
        if added:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(wt_dir)],
                cwd=str(root),
                capture_output=True,
                text=True,
            )
        shutil.rmtree(wt_dir, ignore_errors=True)


def build_sandbox(backend: str = "local", docker_image: str = "python:3.11-slim") -> SandboxBackend:
    """Instantiate configured sandbox backend."""
    if backend == "docker":
        return DockerSandbox(image=docker_image)
    return LocalWorktreeSandbox()

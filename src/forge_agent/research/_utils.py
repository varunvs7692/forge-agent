"""Shared pure helpers for forge-agent research modules."""

from __future__ import annotations

from pathlib import Path

from forge_agent.core.models import BenchmarkTask


def is_test_path(rel_path: str) -> bool:
    """Return True if a relative path belongs to test files."""
    norm = rel_path.replace("\\", "/")
    name = Path(norm).name
    return norm.startswith("tests/") or name.startswith("test_")


def select_target_code_file(task: BenchmarkTask) -> str:
    """Select the primary module under test inside a BenchmarkTask workspace."""
    candidates = [
        rel
        for rel in sorted(task.files)
        if rel.endswith(".py")
        and not is_test_path(rel)
        and Path(rel).name != "__init__.py"
    ]
    if not candidates:
        return next(iter(task.files))
    if len(candidates) == 1:
        return candidates[0]

    test_blob = "\n".join(
        src for rel, src in task.files.items() if is_test_path(rel)
    ).lower()
    issue_blob = f"{task.title} {task.description}".lower()

    def _rank(rel: str) -> tuple[float, str]:
        stem = Path(rel).stem.lower()
        content = task.files[rel]
        score = 0.0
        if f".{stem} " in test_blob or f"import {stem}" in test_blob:
            score += 10.0
        if stem in issue_blob:
            score += 5.0
        if "def " in content:
            score += 3.0
        score += min(2.0, len(content.splitlines()) / 100.0)
        return (-score, rel)

    return min(candidates, key=_rank)

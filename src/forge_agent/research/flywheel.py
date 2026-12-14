"""Rejection-sampled trajectory exporter for closed-loop lora-forge Data Flywheel."""

from __future__ import annotations

import difflib
import json
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from forge_agent.agents.orchestrator import materialize_task_workspace, run_workspace_task
from forge_agent.core.config import ForgeSettings, get_settings
from forge_agent.core.models import AgentMode, BenchmarkTask
from forge_agent.providers.base import LLMProvider
from forge_agent.providers.replay_provider import ReplayCodingProvider
from forge_agent.research._utils import select_target_code_file
from forge_agent.sandbox.runner import SandboxBackend, build_sandbox


class FlywheelTrajectory(BaseModel):
    """Single trajectory record with strict train/eval split metadata for lora-forge."""

    trajectory_id: str
    task_id: str
    split: str
    title: str
    issue_description: str
    test_command: str
    buggy_file: str
    buggy_code: str
    fixed_code: str
    diff: str
    resolved: bool
    steps: int
    total_tokens: int
    prompt_text: str
    completion_text: str
    diff_hunk_prompt: str = ""
    diff_hunk_completion: str = ""
    files: dict[str, str] = Field(default_factory=dict)


class FlywheelExportReport(BaseModel):
    """Summary returned when exporting rejection-sampled Data Flywheel JSONL."""

    export_id: str
    output_path: str
    total_tasks: int
    train_tasks: int
    train_resolved_exported: int
    eval_heldout_tasks: int
    eval_heldout_resolved_oracle: int
    mean_train_tokens: float
    train_task_ids: list[str]
    eval_task_ids: list[str]


def format_flywheel_prompt(title: str, issue_description: str, buggy_file: str, code: str) -> str:
    """Create the deterministic instruction prompt consumed by both Base & Distilled SLM."""
    return (
        f"You are a software bug-fix assistant. Fix `{buggy_file}` and output strictly JSON "
        'with keys {"file", "patched_code"}.\n'
        f"Task: {title}\n"
        f"Details: {issue_description}\n"
        f"File `{buggy_file}`:\n```python\n{code}```\n"
        "JSON:"
    )


def extract_minimal_search_replace(buggy_code: str, fixed_code: str) -> tuple[str, str]:
    """Extract a minimal unique `(search, replace)` block bridging `buggy_code` -> `fixed_code`."""
    if buggy_code == fixed_code:
        return buggy_code, fixed_code
    old_lines = buggy_code.splitlines(keepends=True)
    new_lines = fixed_code.splitlines(keepends=True)
    sm = difflib.SequenceMatcher(None, old_lines, new_lines)
    opcodes = [op for op in sm.get_opcodes() if op[0] != "equal"]
    if not opcodes:
        return buggy_code, fixed_code
    i1 = max(0, opcodes[0][1] - 1)
    i2 = min(len(old_lines), opcodes[-1][2] + 1)
    j1 = max(0, opcodes[0][3] - 1)
    j2 = min(len(new_lines), opcodes[-1][4] + 1)
    search_str = "".join(old_lines[i1:i2])
    replace_str = "".join(new_lines[j1:j2])
    if search_str and buggy_code.count(search_str) == 1:
        return search_str, replace_str
    return buggy_code, fixed_code


def format_diff_hunk_prompt(title: str, issue_description: str, buggy_file: str, code: str) -> str:
    """Create compact JSON search/replace instruction prompt (avoids full-file truncation)."""
    return (
        f"Fix `{buggy_file}`. Output strictly JSON "
        '{"file": ..., "search": ..., "replace": ...}.\n'
        f"Task: {title}\n"
        f"Details: {issue_description}\n"
        f"Code `{buggy_file}`:\n```python\n{code}```\n"
        "JSON:"
    )


def format_diff_hunk_completion(buggy_file: str, buggy_code: str, fixed_code: str) -> str:
    """Create minimal search/replace JSON completion verified to reconstruct `fixed_code`."""
    search_s, replace_s = extract_minimal_search_replace(buggy_code, fixed_code)
    return json.dumps(
        {"file": buggy_file, "search": search_s, "replace": replace_s},
        ensure_ascii=False,
    )


def format_flywheel_completion(buggy_file: str, fixed_code: str) -> str:
    """Create target JSON completion string used for causal LM SFT & NLL evaluation."""
    return json.dumps(
        {"file": buggy_file, "patched_code": fixed_code},
        ensure_ascii=False,
    )


async def export_flywheel_trajectories(
    tasks: list[BenchmarkTask],
    output_path: Path | str,
    train_ratio: float = 0.67,
    provider: LLMProvider | None = None,
    sandbox: SandboxBackend | None = None,
    settings: ForgeSettings | None = None,
) -> FlywheelExportReport:
    """Run forge-agent over tasks and export split JSONL (strictly disjoint train vs heldout)."""
    if len(tasks) < 2:
        raise ValueError("Flywheel export requires at least 2 tasks for disjoint train/eval split.")

    cfg = settings or get_settings()
    active_provider = provider or ReplayCodingProvider(model="replay-solver-v1")
    active_sandbox = sandbox or build_sandbox(cfg.sandbox_backend, cfg.docker_image)

    split_idx = max(1, min(len(tasks) - 1, round(len(tasks) * train_ratio)))
    train_ids = {t.task_id for t in tasks[:split_idx]}
    eval_ids = {t.task_id for t in tasks[split_idx:]}

    records: list[FlywheelTrajectory] = []
    train_tokens: list[int] = []
    train_exported = 0
    eval_oracle_resolved = 0

    for task in tasks:
        split = "train" if task.task_id in train_ids else "eval_heldout"
        target_rel = select_target_code_file(task)
        buggy_code = task.files[target_rel]
        prompt_text = format_flywheel_prompt(
            task.title, task.description, target_rel, buggy_code
        )

        tmp_dir = Path(tempfile.mkdtemp(prefix=f"forge_fw_{task.task_id}_"))
        try:
            materialize_task_workspace(task, tmp_dir)
            metrics, _spans = await run_workspace_task(
                workspace=tmp_dir,
                issue_description=f"{task.title}\n\n{task.description}",
                task_id=task.task_id,
                test_command=task.test_command,
                mode=AgentMode.MULTI_AGENT,
                provider=active_provider,
                sandbox=active_sandbox,
                store=None,
                settings=cfg,
                persist=False,
            )
            fixed_path = tmp_dir / target_rel
            fixed_code = (
                fixed_path.read_text(encoding="utf-8") if fixed_path.exists() else buggy_code
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        # Rejection sampling: keep resolved `train` runs & all `eval_heldout` tasks.
        if split == "train":
            if not metrics.resolved:
                continue
            train_exported += 1
            train_tokens.append(metrics.usage.total_tokens)
        elif metrics.resolved:
            eval_oracle_resolved += 1

        records.append(
            FlywheelTrajectory(
                trajectory_id=f"trj_{uuid.uuid4().hex[:10]}",
                task_id=task.task_id,
                split=split,
                title=task.title,
                issue_description=task.description,
                test_command=task.test_command,
                buggy_file=target_rel,
                buggy_code=buggy_code,
                fixed_code=fixed_code,
                diff=metrics.diff,
                resolved=metrics.resolved,
                steps=metrics.steps,
                total_tokens=metrics.usage.total_tokens,
                prompt_text=prompt_text,
                completion_text=format_flywheel_completion(target_rel, fixed_code),
                diff_hunk_prompt=format_diff_hunk_prompt(
                    task.title, task.description, target_rel, buggy_code
                ),
                diff_hunk_completion=format_diff_hunk_completion(
                    target_rel, buggy_code, fixed_code
                ),
                files=dict(task.files),
            )
        )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(rec.model_dump(mode="json"), ensure_ascii=False) for rec in records]
    out_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    meta: dict[str, Any] = {
        "export_id": f"fw_{uuid.uuid4().hex[:10]}",
        "output_path": str(out_file),
        "total_tasks": len(tasks),
        "train_tasks": len(train_ids),
        "train_resolved_exported": train_exported,
        "eval_heldout_tasks": len(eval_ids),
        "eval_heldout_resolved_oracle": eval_oracle_resolved,
        "mean_train_tokens": round(sum(train_tokens) / max(1, len(train_tokens)), 1),
        "train_task_ids": sorted(train_ids),
        "eval_task_ids": sorted(eval_ids),
    }
    return FlywheelExportReport(**meta)


__all__ = [
    "FlywheelExportReport",
    "FlywheelTrajectory",
    "export_flywheel_trajectories",
    "format_flywheel_completion",
    "format_flywheel_prompt",
]

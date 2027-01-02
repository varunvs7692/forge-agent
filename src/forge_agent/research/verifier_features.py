"""Static AST, diff, and security feature extraction and schemas for LearnedPatchVerifier."""

from __future__ import annotations

import ast
import difflib
import re
import shutil
import tempfile
from pathlib import Path

from pydantic import BaseModel, Field

from forge_agent.agents.orchestrator import materialize_task_workspace
from forge_agent.core.models import BenchmarkTask
from forge_agent.research._utils import is_test_path
from forge_agent.sandbox.ast_critic import analyze_patch_ast
from forge_agent.sandbox.guardrails import inspect_patch_safety
from forge_agent.sandbox.runner import SandboxBackend

FEATURE_NAMES: tuple[str, ...] = (
    "syntax_valid",
    "num_modified_code_files",
    "diff_lines_added_norm",
    "diff_lines_removed_norm",
    "issue_identifier_overlap",
    "modified_test_files",
    "ast_complexity_delta",
    "ast_antipattern_count",
    "security_risk_score",
    "defensive_guard_delta",
)

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_DEFENSIVE_TOKENS: tuple[str, ...] = (
    "if ",
    "min(",
    "max(",
    "compare_digest",
    "isinstance",
    "ValueError",
    "move_to_end",
    "expires",
    "not ",
)


class CandidateSample(BaseModel):
    """Candidate code patch with static zero-exec features and ground-truth pytest label."""

    sample_id: str
    task_id: str
    candidate_kind: str
    resolved: bool
    features: list[float]
    modified_files: list[str] = Field(default_factory=list)


class VerifierEvalReport(BaseModel):
    """Held-out evaluation of LearnedPatchVerifier (zero test execution at inference time)."""

    report_id: str
    train_task_ids: list[str]
    test_task_ids: list[str]
    train_samples: int
    test_samples: int
    train_positives: int
    test_positives: int
    roc_auc: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    top1_selection_pass_rate: float
    random_baseline_pass_rate: float
    oracle_pass_rate: float
    brier_score: float = 0.0
    ece_5bin: float = 0.0
    model_kind: str = "logreg"
    feature_weights: dict[str, float] = Field(default_factory=dict)


def _check_python_syntax(code: str) -> bool:
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


def _collect_diff_lines(old_txt: str, new_txt: str) -> tuple[list[str], list[str]]:
    """Return (added_lines, removed_lines) from a unified diff without header markers."""
    added: list[str] = []
    removed: list[str] = []
    for line in difflib.unified_diff(old_txt.splitlines(), new_txt.splitlines(), lineterm=""):
        if line.startswith("+") and not line.startswith("+++"):
            added.append(line[1:])
        elif line.startswith("-") and not line.startswith("---"):
            removed.append(line[1:])
    return added, removed


def extract_patch_features(
    issue_text: str,
    before_files: dict[str, str],
    after_files: dict[str, str],
) -> list[float]:
    """Extract 10 static zero-execution features comparing baseline vs candidate workspace."""
    all_paths = sorted(set(before_files) | set(after_files))
    changed_paths = [p for p in all_paths if before_files.get(p, "") != after_files.get(p, "")]

    code_changed = [p for p in changed_paths if not is_test_path(p)]
    test_changed = [p for p in changed_paths if is_test_path(p)]

    syntax_ok = 1.0
    added_lines: list[str] = []
    removed_lines: list[str] = []
    max_risk = 0.0
    antipattern_total = 0
    complexity_delta = 0

    for rel in changed_paths:
        old_txt = before_files.get(rel, "")
        new_txt = after_files.get(rel, "")
        if rel.endswith(".py"):
            if not _check_python_syntax(new_txt):
                syntax_ok = 0.0
            else:
                critic = analyze_patch_ast(old_txt, new_txt)
                complexity_delta += critic.complexity_delta
                antipattern_total += len(critic.issues)
        safety = inspect_patch_safety(rel, old_txt, new_txt)
        max_risk = max(max_risk, safety.risk_score)
        added, removed = _collect_diff_lines(old_txt, new_txt)
        added_lines.extend(added)
        removed_lines.extend(removed)

    issue_tokens = {tok.lower() for tok in _IDENT_RE.findall(issue_text)}
    added_blob = "\n".join(added_lines)
    removed_blob = "\n".join(removed_lines)
    added_tokens = {tok.lower() for tok in _IDENT_RE.findall(added_blob)}
    overlap = (
        len(issue_tokens & added_tokens) / max(1, len(issue_tokens))
        if added_tokens
        else 0.0
    )

    guard_added = sum(added_blob.count(tok) for tok in _DEFENSIVE_TOKENS)
    guard_removed = sum(removed_blob.count(tok) for tok in _DEFENSIVE_TOKENS)

    return [
        syntax_ok,
        float(len(code_changed)),
        round(min(2.0, len(added_lines) / 25.0), 4),
        round(min(2.0, len(removed_lines) / 25.0), 4),
        round(overlap, 4),
        1.0 if test_changed else 0.0,
        float(complexity_delta),
        float(antipattern_total),
        round(max_risk, 4),
        float(guard_added - guard_removed),
    ]


def compute_ece(y_true: list[int], probs: list[float], n_bins: int = 5) -> float:
    """Compute expected calibration error across `n_bins` probability buckets."""
    if not y_true:
        return 0.0
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [
            i
            for i, p in enumerate(probs)
            if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)
        ]
        if not idx:
            continue
        acc_b = sum(y_true[i] for i in idx) / len(idx)
        conf_b = sum(probs[i] for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(acc_b - conf_b)
    return round(float(ece), 4)


async def verify_candidate_in_sandbox(
    task: BenchmarkTask,
    candidate_files: dict[str, str],
    sandbox: SandboxBackend,
    timeout_sec: int,
) -> bool:
    """Execute real pytest inside temp sandbox strictly to record dataset label."""
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"forge_vfy_{task.task_id}_"))
    try:
        patched_task = task.model_copy(update={"files": candidate_files})
        materialize_task_workspace(patched_task, tmp_dir)
        res = await sandbox.run_command(
            workspace=tmp_dir,
            command=task.test_command,
            timeout_sec=timeout_sec,
        )
        return res.exit_code == 0 and not res.timed_out
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


__all__ = [
    "FEATURE_NAMES",
    "CandidateSample",
    "VerifierEvalReport",
    "_DEFENSIVE_TOKENS",
    "_IDENT_RE",
    "_check_python_syntax",
    "_collect_diff_lines",
    "compute_ece",
    "extract_patch_features",
    "verify_candidate_in_sandbox",
]

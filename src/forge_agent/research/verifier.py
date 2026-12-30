"""Zero-execution learned patch verifier trained/evaluated with strict task-ID holdout."""

from __future__ import annotations

import ast
import difflib
import random
import re
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from forge_agent.agents.orchestrator import materialize_task_workspace
from forge_agent.core.config import ForgeSettings, get_settings
from forge_agent.core.models import AgentMode, BenchmarkTask
from forge_agent.providers.replay_provider import ReplayCodingProvider
from forge_agent.research._utils import is_test_path, select_target_code_file
from forge_agent.sandbox.ast_critic import analyze_patch_ast
from forge_agent.sandbox.guardrails import inspect_patch_safety
from forge_agent.sandbox.runner import SandboxBackend, build_sandbox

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


class LearnedPatchVerifier:
    """Zero-execution verifier predicting P(tests pass | static diff features)."""

    def __init__(
        self,
        random_state: int = 42,
        model_kind: Literal["logreg", "gbdt"] = "logreg",
    ) -> None:
        self.model_kind = model_kind
        self.scaler = StandardScaler()
        self.clf: LogisticRegression | HistGradientBoostingClassifier = (
            HistGradientBoostingClassifier(max_depth=3, max_iter=60, random_state=random_state)
            if model_kind == "gbdt"
            else LogisticRegression(max_iter=1000, random_state=random_state)
        )
        self._fitted = False

    def fit(self, samples: list[CandidateSample]) -> None:
        """Fit scaler + verifier strictly on training split candidates."""
        x = np.asarray([s.features for s in samples], dtype=np.float64)
        y = np.asarray([1 if s.resolved else 0 for s in samples], dtype=np.int64)
        if len(np.unique(y)) < 2:
            raise ValueError("Training split requires both passing and failing candidate patches.")
        x_scaled = self.scaler.fit_transform(x)
        self.clf.fit(x_scaled, y)
        self._fitted = True

    @property
    def is_fitted(self) -> bool:
        """Return whether fit() has completed."""
        return self._fitted

    def predict_proba(self, features: list[list[float]]) -> list[float]:
        """Return calibrated probability estimates P(resolved=True) without running tests."""
        if not self._fitted:
            raise RuntimeError("LearnedPatchVerifier must be fitted before predict_proba().")
        x = np.asarray(features, dtype=np.float64)
        x_scaled = self.scaler.transform(x)
        probs = self.clf.predict_proba(x_scaled)[:, 1]
        return [round(float(p), 6) for p in probs]

    def score_candidates(
        self,
        issue_text: str,
        before_files: dict[str, str],
        candidates: list[dict[str, str]],
    ) -> list[float]:
        """Return P(resolved=True) for candidate workspace snapshots without running tests."""
        if not self._fitted:
            raise RuntimeError("LearnedPatchVerifier must be fitted before score_candidates().")
        if not candidates:
            return []
        features = [
            extract_patch_features(issue_text, before_files, after_files)
            for after_files in candidates
        ]
        return self.predict_proba(features)

    def feature_weights(self) -> dict[str, float]:
        """Return standardized coefficients (LogReg) or zero-filled names (tree models)."""
        if not self._fitted:
            return {}
        if isinstance(self.clf, LogisticRegression):
            coefs = self.clf.coef_[0]
            return {
                name: round(float(weight), 4)
                for name, weight in zip(FEATURE_NAMES, coefs, strict=True)
            }
        return {name: 0.0 for name in FEATURE_NAMES}


def _compute_ece(y_true: list[int], probs: list[float], n_bins: int = 5) -> float:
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


async def _verify_candidate_in_sandbox(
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


async def generate_candidate_dataset(
    tasks: list[BenchmarkTask],
    settings: ForgeSettings | None = None,
    sandbox: SandboxBackend | None = None,
) -> list[CandidateSample]:
    """Generate labeled passing & failing candidates per task using sandbox verification."""
    from forge_agent.agents.orchestrator import run_workspace_task

    cfg = settings or get_settings()
    active_sandbox = sandbox or build_sandbox(cfg.sandbox_backend, cfg.docker_image)
    provider = ReplayCodingProvider(model="replay-solver-v1")
    samples: list[CandidateSample] = []

    for task in tasks:
        issue_text = f"{task.title}\n{task.description}"
        base_files = dict(task.files)
        code_rel = select_target_code_file(task)
        test_rel = next((r for r in task.files if is_test_path(r)), code_rel)

        variants: list[tuple[str, dict[str, str], bool | None]] = []

        # 1. Resolved workspace generated by ReplayCodingProvider
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"forge_gen_{task.task_id}_"))
        try:
            materialize_task_workspace(task, tmp_dir)
            solved_metrics, _ = await run_workspace_task(
                workspace=tmp_dir,
                issue_description=issue_text,
                task_id=task.task_id,
                test_command=task.test_command,
                mode=AgentMode.MULTI_AGENT,
                provider=provider,
                sandbox=active_sandbox,
                store=None,
                settings=cfg,
                persist=False,
            )
            solved_files = dict(base_files)
            for rel in base_files:
                candidate_path = tmp_dir / rel
                if candidate_path.exists():
                    solved_files[rel] = candidate_path.read_text(encoding="utf-8")
            variants.append(("resolved_agent_patch", solved_files, solved_metrics.resolved))

            # 2. Partial/weak single-agent grep patch (often resolves or introduces partial state)
            tmp_single = Path(tempfile.mkdtemp(prefix=f"forge_sgl_{task.task_id}_"))
            try:
                materialize_task_workspace(task, tmp_single)
                sgl_metrics, _ = await run_workspace_task(
                    workspace=tmp_single,
                    issue_description=issue_text,
                    task_id=task.task_id,
                    test_command=task.test_command,
                    mode=AgentMode.SINGLE_AGENT,
                    provider=provider,
                    sandbox=active_sandbox,
                    store=None,
                    settings=cfg,
                    persist=False,
                )
                sgl_files = dict(base_files)
                for rel in base_files:
                    cand_p = tmp_single / rel
                    if cand_p.exists():
                        sgl_files[rel] = cand_p.read_text(encoding="utf-8")
                variants.append(("single_agent_patch", sgl_files, sgl_metrics.resolved))
            finally:
                shutil.rmtree(tmp_single, ignore_errors=True)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        # 3. Unmodified baseline (buggy code -> negative)
        variants.append(("unmodified_buggy", dict(base_files), None))

        # 4. Syntax-broken edit (negative)
        broken_files = dict(base_files)
        broken_files[code_rel] = base_files[code_rel] + "\ndef _broken_syntax(:\n    return 0\n"
        variants.append(("syntax_error_mutant", broken_files, None))

        # 5. Superficial return-None / guardless edit + test bypass negative
        cheat_files = dict(base_files)
        cheat_files[test_rel] = "def test_stub():\n    assert True\n"
        variants.append(("test_tamper_mutant", cheat_files, None))

        # 6. No-op comment edit touching unrelated variable
        noop_files = dict(base_files)
        noop_files[code_rel] = "# NOTE: investigated issue\n" + base_files[code_rel]
        variants.append(("noop_comment_edit", noop_files, None))

        # 7. Subtle AST-valid logic inversion mutant (hard negative for calibration testing)
        subtle_src = base_files[code_rel]
        if ">=" in subtle_src:
            subtle_src = subtle_src.replace(">=", "<", 1)
        elif "<=" in subtle_src:
            subtle_src = subtle_src.replace("<=", ">", 1)
        elif "return True" in subtle_src:
            subtle_src = subtle_src.replace("return True", "return False", 1)
        else:
            subtle_src = subtle_src + "\n# boundary adjusted\n"
        if subtle_src != base_files[code_rel]:
            subtle_files = dict(base_files)
            subtle_files[code_rel] = subtle_src
            variants.append(("subtle_logic_mutant", subtle_files, None))

        for kind, cand_files, pre_label in variants:
            if pre_label is None:
                label = await _verify_candidate_in_sandbox(
                    task, cand_files, active_sandbox, cfg.sandbox_timeout_sec
                )
            else:
                label = pre_label
            feats = extract_patch_features(issue_text, base_files, cand_files)
            changed = [p for p in cand_files if cand_files[p] != base_files.get(p, "")]
            samples.append(
                CandidateSample(
                    sample_id=f"{task.task_id}_{kind}_{uuid.uuid4().hex[:6]}",
                    task_id=task.task_id,
                    candidate_kind=kind,
                    resolved=label,
                    features=feats,
                    modified_files=changed,
                )
            )

    return samples


def evaluate_verifier_heldout(
    samples: list[CandidateSample],
    train_task_ids: set[str],
    test_task_ids: set[str],
    seed: int = 42,
    model_kind: Literal["logreg", "gbdt"] = "logreg",
) -> VerifierEvalReport:
    """Train LearnedPatchVerifier strictly on `train_task_ids` & score unseen `test_task_ids`."""
    overlap = train_task_ids & test_task_ids
    if overlap:
        raise ValueError(f"Task-ID leakage detected between train and test splits: {overlap}")

    train_samples = [s for s in samples if s.task_id in train_task_ids]
    test_samples = [s for s in samples if s.task_id in test_task_ids]
    if not train_samples or not test_samples:
        raise ValueError("Both train_samples and test_samples must be non-empty.")

    verifier = LearnedPatchVerifier(random_state=seed, model_kind=model_kind)
    verifier.fit(train_samples)

    probs = verifier.predict_proba([s.features for s in test_samples])
    y_true = [1 if s.resolved else 0 for s in test_samples]
    y_pred = [1 if p >= 0.5 else 0 for p in probs]

    roc_auc = (
        float(roc_auc_score(y_true, probs))
        if len(set(y_true)) >= 2
        else 0.5
    )

    # Per-task Best-of-N reranking (Zero-execution Top-1 selection vs Random vs Oracle)
    rng = random.Random(seed)
    by_task: dict[str, list[tuple[CandidateSample, float]]] = {}
    for sample, prob in zip(test_samples, probs, strict=True):
        by_task.setdefault(sample.task_id, []).append((sample, prob))

    top1_hits = 0
    random_hits = 0
    oracle_hits = 0
    for task_group in by_task.values():
        best_sample, _ = max(task_group, key=lambda item: item[1])
        top1_hits += int(best_sample.resolved)
        rand_sample, _ = rng.choice(task_group)
        random_hits += int(rand_sample.resolved)
        oracle_hits += int(any(s.resolved for s, _ in task_group))

    num_tasks = max(1, len(by_task))
    return VerifierEvalReport(
        report_id=f"vfy_{uuid.uuid4().hex[:10]}",
        train_task_ids=sorted(train_task_ids),
        test_task_ids=sorted(test_task_ids),
        train_samples=len(train_samples),
        test_samples=len(test_samples),
        train_positives=sum(1 for s in train_samples if s.resolved),
        test_positives=sum(1 for s in test_samples if s.resolved),
        roc_auc=round(roc_auc, 4),
        accuracy=round(float(accuracy_score(y_true, y_pred)), 4),
        precision=round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        recall=round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        f1=round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        top1_selection_pass_rate=round(top1_hits / num_tasks, 4),
        random_baseline_pass_rate=round(random_hits / num_tasks, 4),
        oracle_pass_rate=round(oracle_hits / num_tasks, 4),
        brier_score=round(float(brier_score_loss(y_true, probs)), 4),
        ece_5bin=_compute_ece(y_true, probs),
        model_kind=model_kind,
        feature_weights=verifier.feature_weights(),
    )


def evaluate_verifier_ablation(
    samples: list[CandidateSample],
    train_task_ids: set[str],
    test_task_ids: set[str],
    seed: int = 42,
) -> dict[str, VerifierEvalReport]:
    """Compare LogisticRegression vs HistGradientBoosting calibration & ranking held-out."""
    return {
        "logreg": evaluate_verifier_heldout(
            samples, train_task_ids, test_task_ids, seed=seed, model_kind="logreg"
        ),
        "gbdt": evaluate_verifier_heldout(
            samples, train_task_ids, test_task_ids, seed=seed, model_kind="gbdt"
        ),
    }


__all__ = [
    "FEATURE_NAMES",
    "CandidateSample",
    "LearnedPatchVerifier",
    "VerifierEvalReport",
    "evaluate_verifier_ablation",
    "evaluate_verifier_heldout",
    "extract_patch_features",
    "generate_candidate_dataset",
]

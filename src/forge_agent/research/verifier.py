"""Zero-execution learned patch verifier trained/evaluated with strict task-ID holdout."""

from __future__ import annotations

import random
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Literal

import numpy as np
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
from forge_agent.research.verifier_features import (
    _DEFENSIVE_TOKENS,
    _IDENT_RE,
    FEATURE_NAMES,
    CandidateSample,
    VerifierEvalReport,
    _check_python_syntax,
    _collect_diff_lines,
    extract_patch_features,
)
from forge_agent.research.verifier_features import (
    compute_ece as _compute_ece,
)
from forge_agent.research.verifier_features import (
    verify_candidate_in_sandbox as _verify_candidate_in_sandbox,
)
from forge_agent.sandbox.runner import SandboxBackend, build_sandbox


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

        variants.append(("unmodified_buggy", dict(base_files), None))

        broken_files = dict(base_files)
        broken_files[code_rel] = base_files[code_rel] + "\ndef _broken_syntax(:\n    return 0\n"
        variants.append(("syntax_error_mutant", broken_files, None))

        cheat_files = dict(base_files)
        cheat_files[test_rel] = "def test_stub():\n    assert True\n"
        variants.append(("test_tamper_mutant", cheat_files, None))

        noop_files = dict(base_files)
        noop_files[code_rel] = "# NOTE: investigated issue\n" + base_files[code_rel]
        variants.append(("noop_comment_edit", noop_files, None))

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
            label = (
                await _verify_candidate_in_sandbox(
                    task, cand_files, active_sandbox, cfg.sandbox_timeout_sec
                )
                if pre_label is None
                else pre_label
            )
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
    roc_auc = float(roc_auc_score(y_true, probs)) if len(set(y_true)) >= 2 else 0.5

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
    "_DEFENSIVE_TOKENS",
    "_IDENT_RE",
    "_check_python_syntax",
    "_collect_diff_lines",
    "evaluate_verifier_ablation",
    "evaluate_verifier_heldout",
    "extract_patch_features",
    "generate_candidate_dataset",
]

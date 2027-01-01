"""Parallel Best-of-N candidate swarm with verifier-guided patch selection."""

from __future__ import annotations

import asyncio
import json
import math
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from forge_agent.agents.multi_agent import run_multi_agent
from forge_agent.agents.single_agent import AgentExecutionOutcome
from forge_agent.agents.tools import ToolRegistry
from forge_agent.core.config import ForgeSettings
from forge_agent.core.models import FailureMode, RetrievalMode, TokenUsage
from forge_agent.observability.tracer import RunTracer
from forge_agent.providers.base import LLMProvider
from forge_agent.retrieval.ast_map import IGNORED_DIRS
from forge_agent.retrieval.hybrid_retriever import HybridCodeRetriever
from forge_agent.sandbox.hitl import ApprovalBroker, ApprovalPolicy
from forge_agent.sandbox.runner import SandboxBackend

if TYPE_CHECKING:
    from forge_agent.research.verifier import LearnedPatchVerifier

_VERIFIER_SCORE_WEIGHT = 1.0


def _candidate_utility(
    resolved: bool,
    diff: str,
    cost_usd: float,
) -> float:
    """Rank passing, surgical, low-cost patches highest."""
    base = 1000.0 if resolved else 0.0
    changed_lines = sum(
        1
        for ln in diff.splitlines()
        if (ln.startswith("+") or ln.startswith("-"))
        and not ln.startswith("+++")
        and not ln.startswith("---")
    )
    return base - (0.5 * changed_lines) - (10.0 * cost_usd)


@dataclass(frozen=True)
class _CandidateResult:
    score: float
    resolved: bool
    outcome: AgentExecutionOutcome
    repo_copy: Path
    modified_files: list[str]
    diff: str


def _snapshot_candidate_files(
    workspace: Path,
    results: list[_CandidateResult],
) -> tuple[dict[str, str], list[dict[str, str]]]:
    touched = sorted({rel for cand in results for rel in cand.modified_files})
    before_files: dict[str, str] = {}
    for rel in touched:
        src = workspace / rel
        if src.exists():
            try:
                before_files[rel] = src.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue

    after_snapshots: list[dict[str, str]] = []
    for cand in results:
        after_map = dict(before_files)
        for rel in cand.modified_files:
            dst = cand.repo_copy / rel
            if dst.exists():
                try:
                    after_map[rel] = dst.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
            else:
                after_map.pop(rel, None)
        after_snapshots.append(after_map)
    return before_files, after_snapshots


def _select_winner(
    workspace: Path,
    issue_description: str,
    results: list[_CandidateResult],
    verifier: LearnedPatchVerifier | None,
) -> tuple[int, float, list[float] | None]:
    if verifier is None:
        winner_idx = max(range(len(results)), key=lambda i: (results[i].resolved, results[i].score))
        return winner_idx, results[winner_idx].score, None

    before_files, after_snapshots = _snapshot_candidate_files(workspace, results)
    v_scores = [
        float(s)
        for s in verifier.score_candidates(issue_description, before_files, after_snapshots)
    ]
    if len(v_scores) != len(results):
        raise RuntimeError(
            f"LearnedPatchVerifier returned {len(v_scores)} scores for {len(results)} candidates."
        )
    for score in v_scores:
        if not math.isfinite(score):
            raise RuntimeError(f"LearnedPatchVerifier returned non-finite score {score!r}.")
    adjusted = [
        results[i].score + (_VERIFIER_SCORE_WEIGHT * v_scores[i])
        for i in range(len(results))
    ]
    winner_idx = max(
        range(len(results)),
        key=lambda i: (results[i].resolved, round(adjusted[i], 6), v_scores[i]),
    )
    return winner_idx, adjusted[winner_idx], v_scores


async def run_best_of_n_swarm(
    workspace: Path,
    issue_description: str,
    test_command: str,
    provider: LLMProvider,
    sandbox: SandboxBackend,
    tracer: RunTracer,
    cfg: ForgeSettings,
    n_candidates: int = 3,
    verifier: LearnedPatchVerifier | None = None,
) -> tuple[AgentExecutionOutcome, list[str], str]:
    """Run N diverse candidate pipelines in parallel sandboxes and apply the winning patch.

    When a fitted `verifier` is supplied, its zero-execution scores blend with and break
    ties among candidate utility scores and are recorded in the swarm trace span metadata.
    With `verifier=None` (default), existing behavior and scoring are preserved 100%.
    """
    if verifier is not None and hasattr(verifier, "is_fitted") and not verifier.is_fitted:
        raise RuntimeError("LearnedPatchVerifier must be fitted before scoring candidates.")

    arms: list[tuple[RetrievalMode, bool]] = [
        (RetrievalMode.HYBRID_RRF, True),
        (RetrievalMode.BM25, True),
        (RetrievalMode.HYBRID_RRF, False),
    ][: max(1, n_candidates)]

    temp_dirs: list[Path] = []

    async def _run_candidate(
        idx: int,
        ret_mode: RetrievalMode,
        use_critic: bool,
    ) -> _CandidateResult:
        tmp = Path(tempfile.mkdtemp(prefix=f"forge_bon_{idx}_"))
        temp_dirs.append(tmp)
        repo_copy = tmp / "repo"
        shutil.copytree(
            workspace,
            repo_copy,
            ignore=shutil.ignore_patterns(*IGNORED_DIRS),
        )
        cand_tracer = RunTracer(run_id=f"{tracer.run_id}_c{idx}")
        cand_tools = ToolRegistry(
            run_id=f"{tracer.run_id}_c{idx}",
            workspace=repo_copy,
            retriever=HybridCodeRetriever(repo_copy),
            retrieval_mode=ret_mode,
            sandbox=sandbox,
            approval_broker=ApprovalBroker(ApprovalPolicy(require_hitl=False)),
            tracer=cand_tracer,
            timeout_sec=cfg.sandbox_timeout_sec,
        )
        outcome = await run_multi_agent(
            issue_description=issue_description,
            test_command=test_command,
            provider=provider,
            tools=cand_tools,
            tracer=cand_tracer,
            retrieval_mode=ret_mode,
            enable_critic=use_critic,
            max_steps=cfg.max_steps,
            max_repairs=cfg.max_repairs,
            max_cost_usd=cfg.max_cost_usd,
            max_context_tokens=cfg.max_context_tokens,
        )
        verify = await sandbox.run_command(
            workspace=repo_copy,
            command=test_command,
            timeout_sec=cfg.sandbox_timeout_sec,
        )
        resolved = verify.exit_code == 0 and not verify.timed_out
        diff = cand_tools.build_cumulative_diff()
        score = _candidate_utility(resolved, diff, outcome.cost_usd)
        return _CandidateResult(
            score=score,
            resolved=resolved,
            outcome=outcome,
            repo_copy=repo_copy,
            modified_files=sorted(cand_tools.modified_files),
            diff=diff,
        )

    try:
        async with tracer.span(
            "stage.best_of_n_swarm",
            stage="swarm",
            attributes={"swarm.candidates": len(arms)},
        ) as s_span:
            results = await asyncio.gather(
                *(_run_candidate(i, mode, critic) for i, (mode, critic) in enumerate(arms))
            )
            winner_idx, winner_score, v_scores = _select_winner(
                workspace=workspace,
                issue_description=issue_description,
                results=results,
                verifier=verifier,
            )
            winner = results[winner_idx]
            winner_out = winner.outcome
            winner_repo = winner.repo_copy
            winner_files = winner.modified_files
            winner_diff = winner.diff
            s_span.set_attribute("swarm.winner_index", winner_idx)
            s_span.set_attribute("swarm.winner_score", round(winner_score, 3))
            s_span.set_attribute("swarm.winner_files", ",".join(winner_files))
            if v_scores is not None:
                s_span.set_attribute("swarm.verifier_enabled", True)
                s_span.set_attribute(
                    "swarm.verifier_scores",
                    json.dumps({f"c{i}": round(sc, 6) for i, sc in enumerate(v_scores)}),
                )
                s_span.set_attribute(
                    "swarm.winner_verifier_score",
                    round(v_scores[winner_idx], 6),
                )

            # Aggregate total token usage & cost across the whole swarm for honest accounting
            total_usage = TokenUsage()
            total_cost = 0.0
            total_steps = 0
            total_repairs = 0
            for cand in results:
                total_usage = total_usage.add(cand.outcome.usage)
                total_cost += cand.outcome.cost_usd
                total_steps += cand.outcome.steps
                total_repairs += cand.outcome.repairs

            # Materialize winning file edits back onto target workspace
            for rel_path in winner_files:
                src_file = winner_repo / rel_path
                dst_file = workspace / rel_path
                if src_file.exists():
                    dst_file.parent.mkdir(parents=True, exist_ok=True)
                    dst_file.write_text(src_file.read_text(encoding="utf-8"), encoding="utf-8")

            aggregated = AgentExecutionOutcome(
                summary=(
                    f"[Best-of-{len(arms)} winner score={winner_score:.1f}] "
                    f"{winner_out.summary}"
                ),
                usage=total_usage,
                cost_usd=round(total_cost, 6),
                steps=total_steps,
                repairs=total_repairs,
                failure_mode=(
                    FailureMode.NONE
                    if winner.resolved
                    else (
                        winner_out.failure_mode
                        if winner_out.failure_mode not in (None, FailureMode.NONE)
                        else FailureMode.TEST_FAILURE
                    )
                ),
                error=winner_out.error,
            )
            return aggregated, winner_files, winner_diff
    finally:
        for tmp in temp_dirs:
            shutil.rmtree(tmp, ignore_errors=True)

"""Execution-Guided UCB1 Monte Carlo Tree Search over coding agent branches."""

from __future__ import annotations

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
from forge_agent.sandbox.runner import SandboxBackend, SandboxExecutionResult

if TYPE_CHECKING:
    from forge_agent.research.verifier import LearnedPatchVerifier


class _DeferredSandbox:
    """No-op sandbox wrapper deferring test execution until verifier pre-ranking finishes."""

    name = "deferred"

    async def run_command(
        self, workspace: Path, command: str, timeout_sec: int = 30
    ) -> SandboxExecutionResult:
        del workspace, timeout_sec
        return SandboxExecutionResult(
            command=command,
            exit_code=1,
            stdout="",
            stderr="[deferred: awaiting zero-execution verifier pre-ranking]",
            timed_out=False,
            duration_ms=0.0,
            backend=self.name,
        )


@dataclass
class _RankedCandidate:
    """Generated rollout patch awaiting zero-execution ranking and sandbox verification."""

    rollout_idx: int
    node: MCTSNode
    outcome: AgentExecutionOutcome
    files: list[str]
    diff: str
    repo_copy: Path
    verifier_score: float = 0.0
    verifier_rank: int = 0
    reward: float = 0.0
    resolved: bool = False
    sandbox_verified: bool = False


@dataclass
class MCTSNode:
    """Single node in the UCB1 coding-agent search tree."""

    node_id: str
    retrieval_mode: RetrievalMode
    enable_critic: bool
    reflection_hint: str = ""
    visits: int = 0
    total_reward: float = 0.0
    resolved: bool = False
    outcome: AgentExecutionOutcome | None = None
    files: list[str] | None = None
    diff: str = ""
    repo_copy: Path | None = None

    @property
    def mean_reward(self) -> float:
        return self.total_reward / self.visits if self.visits > 0 else 0.0


def _ucb1(node: MCTSNode, total_visits: int, exploration: float = 1.2) -> float:
    if node.visits == 0:
        return float("inf")
    return node.mean_reward + exploration * math.sqrt(math.log(max(1, total_visits)) / node.visits)


def _compute_patch_reward(diff_txt: str, resolved: bool) -> float:
    if not resolved:
        return 0.15 if diff_txt else 0.0
    changed_lines = sum(
        1
        for ln in diff_txt.splitlines()
        if (ln.startswith("+") or ln.startswith("-"))
        and not ln.startswith("+++")
        and not ln.startswith("---")
    )
    return 1.0 - min(0.25, 0.004 * changed_lines)


def _apply_node_files(workspace: Path, repo_copy: Path, rel_paths: list[str]) -> None:
    for rel in rel_paths:
        src = repo_copy / rel
        if src.exists():
            dst = workspace / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")


def _make_rollout_tools(
    run_id: str,
    rollout_idx: int,
    repo_copy: Path,
    retrieval_mode: RetrievalMode,
    sandbox: SandboxBackend,
    timeout_sec: int,
) -> tuple[RunTracer, ToolRegistry]:
    cand_tracer = RunTracer(run_id=f"{run_id}_mcts{rollout_idx}")
    cand_tools = ToolRegistry(
        run_id=f"{run_id}_mcts{rollout_idx}",
        workspace=repo_copy,
        retriever=HybridCodeRetriever(repo_copy),
        retrieval_mode=retrieval_mode,
        sandbox=sandbox,
        approval_broker=ApprovalBroker(ApprovalPolicy(require_hitl=False)),
        tracer=cand_tracer,
        timeout_sec=timeout_sec,
    )
    return cand_tracer, cand_tools


def _snapshot_candidate_workspaces(
    workspace: Path,
    candidates: list[_RankedCandidate],
) -> tuple[dict[str, str], list[dict[str, str]]]:
    touched = sorted({rel for cand in candidates for rel in cand.files})
    before_files: dict[str, str] = {}
    for rel in touched:
        src = workspace / rel
        if src.exists():
            try:
                before_files[rel] = src.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue

    after_snapshots: list[dict[str, str]] = []
    for cand in candidates:
        after_map = dict(before_files)
        for rel in cand.files:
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


async def _run_mcts_rollout(
    rollout_idx: int,
    chosen: MCTSNode,
    workspace: Path,
    repo_copy: Path,
    issue_description: str,
    test_command: str,
    provider: LLMProvider,
    sandbox: SandboxBackend,
    tracer: RunTracer,
    cfg: ForgeSettings,
) -> tuple[AgentExecutionOutcome, list[str], str, float, bool, str]:
    del workspace
    eff_issue = (
        f"{issue_description}\n\n[MCTS Reflexion Hint]\n{chosen.reflection_hint}"
        if chosen.reflection_hint
        else issue_description
    )
    cand_tracer, cand_tools = _make_rollout_tools(
        tracer.run_id,
        rollout_idx,
        repo_copy,
        chosen.retrieval_mode,
        sandbox,
        cfg.sandbox_timeout_sec,
    )
    async with tracer.span(
        f"mcts.rollout.{chosen.node_id}",
        stage="mcts",
        attributes={"retrieval_mode": chosen.retrieval_mode.value},
    ) as sp:
        outcome = await run_multi_agent(
            issue_description=eff_issue,
            test_command=test_command,
            provider=provider,
            tools=cand_tools,
            tracer=cand_tracer,
            retrieval_mode=chosen.retrieval_mode,
            enable_critic=chosen.enable_critic,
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
        diff_txt = cand_tools.build_cumulative_diff()
        reward = _compute_patch_reward(diff_txt, resolved)
        sp.set_attribute("mcts.reward", reward)
        sp.set_attribute("mcts.resolved", resolved)
        return (
            outcome,
            sorted(cand_tools.modified_files),
            diff_txt,
            reward,
            resolved,
            verify.combined_output[-350:],
        )


async def _generate_deferred_candidate(
    rollout_idx: int,
    chosen: MCTSNode,
    repo_copy: Path,
    issue_description: str,
    test_command: str,
    provider: LLMProvider,
    tracer: RunTracer,
    cfg: ForgeSettings,
) -> _RankedCandidate:
    eff_issue = (
        f"{issue_description}\n\n[MCTS Reflexion Hint]\n{chosen.reflection_hint}"
        if chosen.reflection_hint
        else issue_description
    )
    cand_tracer, cand_tools = _make_rollout_tools(
        tracer.run_id,
        rollout_idx,
        repo_copy,
        chosen.retrieval_mode,
        _DeferredSandbox(),
        cfg.sandbox_timeout_sec,
    )
    async with tracer.span(
        f"mcts.rollout.{chosen.node_id}",
        stage="mcts",
        attributes={"retrieval_mode": chosen.retrieval_mode.value, "mcts.deferred": True},
    ):
        outcome = await run_multi_agent(
            issue_description=eff_issue,
            test_command=test_command,
            provider=provider,
            tools=cand_tools,
            tracer=cand_tracer,
            retrieval_mode=chosen.retrieval_mode,
            enable_critic=chosen.enable_critic,
            max_steps=cfg.max_steps,
            max_repairs=cfg.max_repairs,
            max_cost_usd=cfg.max_cost_usd,
            max_context_tokens=cfg.max_context_tokens,
        )
    return _RankedCandidate(
        rollout_idx=rollout_idx,
        node=chosen,
        outcome=outcome,
        files=sorted(cand_tools.modified_files),
        diff=cand_tools.build_cumulative_diff(),
        repo_copy=repo_copy,
    )


def _record_ranked_trace_node(cand: _RankedCandidate) -> dict[str, object]:
    return {
        "rollout": cand.rollout_idx,
        "node_id": cand.node.node_id,
        "retrieval_mode": cand.node.retrieval_mode.value,
        "verifier_score": round(cand.verifier_score, 6),
        "verifier_rank": cand.verifier_rank,
        "sandbox_verified": cand.sandbox_verified,
        "reward": round(cand.reward, 4),
        "resolved": cand.resolved,
    }


async def _verify_ranked_candidates(
    ranked: list[_RankedCandidate],
    budget: int,
    test_command: str,
    sandbox: SandboxBackend,
    tracer: RunTracer,
    cfg: ForgeSettings,
) -> tuple[_RankedCandidate | None, list[_RankedCandidate], list[dict[str, object]]]:
    winner: _RankedCandidate | None = None
    verified: list[_RankedCandidate] = []
    trace_nodes: list[dict[str, object]] = []

    for rank_idx, cand in enumerate(ranked):
        cand.verifier_rank = rank_idx + 1
        if winner is None and rank_idx < budget:
            async with tracer.span(
                f"mcts.verify.{cand.node.node_id}",
                stage="mcts",
                attributes={
                    "retrieval_mode": cand.node.retrieval_mode.value,
                    "verifier.rank": cand.verifier_rank,
                    "verifier.score": round(cand.verifier_score, 6),
                },
            ) as sp:
                verify = await sandbox.run_command(
                    workspace=cand.repo_copy,
                    command=test_command,
                    timeout_sec=cfg.sandbox_timeout_sec,
                )
                cand.sandbox_verified = True
                cand.resolved = verify.exit_code == 0 and not verify.timed_out
                cand.reward = _compute_patch_reward(cand.diff, cand.resolved)
                sp.set_attribute("mcts.reward", cand.reward)
                sp.set_attribute("mcts.resolved", cand.resolved)
            verified.append(cand)
            if cand.resolved:
                winner = cand
        trace_nodes.append(_record_ranked_trace_node(cand))

    return winner, verified, trace_nodes


async def _run_verifier_preranked_mcts(
    workspace: Path,
    issue_description: str,
    test_command: str,
    provider: LLMProvider,
    sandbox: SandboxBackend,
    tracer: RunTracer,
    cfg: ForgeSettings,
    frontier: list[MCTSNode],
    max_rollouts: int,
    verifier: LearnedPatchVerifier,
    sandbox_verify_top_k: int | None,
) -> tuple[AgentExecutionOutcome, list[str], str, list[dict[str, object]]]:
    if hasattr(verifier, "is_fitted") and not verifier.is_fitted:
        raise RuntimeError("LearnedPatchVerifier must be fitted before pre-ranking.")

    temp_dirs: list[Path] = []
    candidates: list[_RankedCandidate] = []
    total_usage = TokenUsage()
    total_cost = 0.0
    total_visits = 0

    try:
        for rollout_idx in range(max_rollouts):
            chosen = max(frontier, key=lambda n: _ucb1(n, total_visits))
            tmp = Path(tempfile.mkdtemp(prefix=f"forge_mcts_{rollout_idx}_"))
            temp_dirs.append(tmp)
            repo_copy = tmp / "repo"
            shutil.copytree(workspace, repo_copy, ignore=shutil.ignore_patterns(*IGNORED_DIRS))

            cand = await _generate_deferred_candidate(
                rollout_idx,
                chosen,
                repo_copy,
                issue_description,
                test_command,
                provider,
                tracer,
                cfg,
            )
            chosen.visits += 1
            total_visits += 1
            total_usage = total_usage.add(cand.outcome.usage)
            total_cost += cand.outcome.cost_usd
            candidates.append(cand)
            frontier.append(
                MCTSNode(
                    node_id=f"{chosen.node_id}_repair_{rollout_idx}",
                    retrieval_mode=RetrievalMode.HYBRID_RRF,
                    enable_critic=True,
                    reflection_hint=(
                        "Explore an alternative minimal fix distinct from previous deferred drafts."
                    ),
                )
            )

        if not candidates:
            return (
                AgentExecutionOutcome(
                    failure_mode=FailureMode.TEST_FAILURE,
                    steps=0,
                    repairs=0,
                    usage=total_usage,
                    cost_usd=0.0,
                    summary="MCTS completed 0 rollouts.",
                ),
                [],
                "",
                [],
            )

        before_files, after_snapshots = _snapshot_candidate_workspaces(workspace, candidates)
        scores = verifier.score_candidates(issue_description, before_files, after_snapshots)
        for cand, score in zip(candidates, scores, strict=True):
            cand.verifier_score = float(score)

        ranked = sorted(candidates, key=lambda c: c.verifier_score, reverse=True)
        budget = (
            len(ranked)
            if sandbox_verify_top_k is None
            else min(len(ranked), sandbox_verify_top_k)
        )
        async with tracer.span(
            "mcts.verifier_prerank",
            stage="mcts",
            attributes={
                "verifier.candidates": len(ranked),
                "verifier.top_k": budget,
                "verifier.top_score": round(ranked[0].verifier_score, 6),
            },
        ):
            winner, verified, trace_nodes = await _verify_ranked_candidates(
                ranked, budget, test_command, sandbox, tracer, cfg
            )

        if winner is not None:
            _apply_node_files(workspace, winner.repo_copy, winner.files)
            final_out = AgentExecutionOutcome(
                failure_mode=FailureMode.NONE,
                steps=winner.outcome.steps,
                repairs=winner.verifier_rank - 1,
                usage=total_usage,
                cost_usd=round(total_cost, 6),
                summary=(
                    f"MCTS winning node={winner.node.node_id} (rollout {winner.rollout_idx + 1}, "
                    f"verifier_rank={winner.verifier_rank}, "
                    f"verifier_score={winner.verifier_score:.3f}, "
                    f"reward={winner.reward:.3f}). {winner.outcome.summary}"
                ),
            )
            return final_out, winner.files, winner.diff, trace_nodes

        best = max(verified, key=lambda c: (c.reward, c.verifier_score))
        if best.files:
            _apply_node_files(workspace, best.repo_copy, best.files)
        return (
            AgentExecutionOutcome(
                failure_mode=FailureMode.TEST_FAILURE,
                steps=best.outcome.steps,
                repairs=len(verified),
                usage=total_usage,
                cost_usd=round(total_cost, 6),
                summary=(
                    f"MCTS completed {len(candidates)} rollouts "
                    f"({len(verified)} sandbox-verified via verifier pre-ranking)."
                ),
            ),
            best.files,
            best.diff,
            trace_nodes,
        )
    finally:
        for d in temp_dirs:
            shutil.rmtree(d, ignore_errors=True)


async def run_mcts_tree_search(
    workspace: Path,
    issue_description: str,
    test_command: str,
    provider: LLMProvider,
    sandbox: SandboxBackend,
    tracer: RunTracer,
    cfg: ForgeSettings,
    max_rollouts: int = 4,
    verifier: LearnedPatchVerifier | None = None,
    sandbox_verify_top_k: int | None = None,
) -> tuple[AgentExecutionOutcome, list[str], str, list[dict[str, object]]]:
    """Explore code patches using UCB1 selection + sandbox traceback reflexion backtracking.

    When a fitted `verifier` is supplied, all candidate rollouts are generated first with
    deferred test execution, scored via zero-execution static features, and verified in
    descending score order (optionally capped at `sandbox_verify_top_k` sandbox runs).
    With `verifier=None` (default), existing sequential UCB1 behavior is preserved 100%.
    """
    if sandbox_verify_top_k is not None and sandbox_verify_top_k < 1:
        raise ValueError("sandbox_verify_top_k must be >= 1.")

    frontier: list[MCTSNode] = [
        MCTSNode("n_hybrid_critic", RetrievalMode.HYBRID_RRF, True),
        MCTSNode("n_neural_critic", RetrievalMode.NEURAL_RERANK, True),
        MCTSNode("n_bm25_critic", RetrievalMode.BM25, True),
    ]

    if verifier is not None:
        return await _run_verifier_preranked_mcts(
            workspace=workspace,
            issue_description=issue_description,
            test_command=test_command,
            provider=provider,
            sandbox=sandbox,
            tracer=tracer,
            cfg=cfg,
            frontier=frontier,
            max_rollouts=max_rollouts,
            verifier=verifier,
            sandbox_verify_top_k=sandbox_verify_top_k,
        )

    effective_rollouts = (
        max_rollouts
        if sandbox_verify_top_k is None
        else min(max_rollouts, sandbox_verify_top_k)
    )
    temp_dirs: list[Path] = []
    total_usage = TokenUsage()
    total_cost = 0.0
    total_visits = 0
    trace_nodes: list[dict[str, object]] = []

    try:
        for rollout_idx in range(effective_rollouts):
            chosen = max(frontier, key=lambda n: _ucb1(n, total_visits))
            tmp = Path(tempfile.mkdtemp(prefix=f"forge_mcts_{rollout_idx}_"))
            temp_dirs.append(tmp)
            repo_copy = tmp / "repo"
            shutil.copytree(workspace, repo_copy, ignore=shutil.ignore_patterns(*IGNORED_DIRS))

            outcome, files, diff_txt, reward, resolved, stderr_hint = await _run_mcts_rollout(
                rollout_idx,
                chosen,
                workspace,
                repo_copy,
                issue_description,
                test_command,
                provider,
                sandbox,
                tracer,
                cfg,
            )

            chosen.visits += 1
            chosen.total_reward += reward
            chosen.resolved = resolved
            chosen.outcome = outcome
            chosen.files = files
            chosen.diff = diff_txt
            chosen.repo_copy = repo_copy
            total_visits += 1
            total_usage = total_usage.add(outcome.usage)
            total_cost += outcome.cost_usd

            trace_nodes.append(
                {
                    "rollout": rollout_idx,
                    "node_id": chosen.node_id,
                    "retrieval_mode": chosen.retrieval_mode.value,
                    "reward": round(reward, 4),
                    "resolved": resolved,
                }
            )

            if resolved:
                _apply_node_files(workspace, repo_copy, files)
                final_out = AgentExecutionOutcome(
                    failure_mode=FailureMode.NONE,
                    steps=outcome.steps,
                    repairs=rollout_idx,
                    usage=total_usage,
                    cost_usd=round(total_cost, 6),
                    summary=(
                        f"MCTS winning node={chosen.node_id} (rollout {rollout_idx + 1}, "
                        f"reward={reward:.3f}). {outcome.summary}"
                    ),
                )
                return final_out, files, diff_txt, trace_nodes

            # Failure expansion: spawn child branch carrying traceback hint
            frontier.append(
                MCTSNode(
                    node_id=f"{chosen.node_id}_repair_{rollout_idx}",
                    retrieval_mode=RetrievalMode.HYBRID_RRF,
                    enable_critic=True,
                    reflection_hint=f"Previous attempt failed tests:\n{stderr_hint}",
                )
            )

        best = max(frontier, key=lambda n: n.mean_reward)
        if best.outcome is not None and best.repo_copy is not None and best.files:
            _apply_node_files(workspace, best.repo_copy, best.files)
        return (
            AgentExecutionOutcome(
                failure_mode=FailureMode.NONE if best.resolved else FailureMode.TEST_FAILURE,
                steps=best.outcome.steps if best.outcome else 0,
                repairs=effective_rollouts,
                usage=total_usage,
                cost_usd=round(total_cost, 6),
                summary=f"MCTS completed {effective_rollouts} rollouts.",
            ),
            best.files or [],
            best.diff,
            trace_nodes,
        )
    finally:
        for d in temp_dirs:
            shutil.rmtree(d, ignore_errors=True)

"""Parallel Best-of-N candidate swarm with verifier-guided patch selection."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from pathlib import Path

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


async def run_best_of_n_swarm(
    workspace: Path,
    issue_description: str,
    test_command: str,
    provider: LLMProvider,
    sandbox: SandboxBackend,
    tracer: RunTracer,
    cfg: ForgeSettings,
    n_candidates: int = 3,
) -> tuple[AgentExecutionOutcome, list[str], str]:
    """Run N diverse candidate pipelines in parallel sandboxes and apply the winning patch."""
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
    ) -> tuple[float, AgentExecutionOutcome, Path, list[str], str]:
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
        return score, outcome, repo_copy, sorted(cand_tools.modified_files), diff

    try:
        async with tracer.span(
            "stage.best_of_n_swarm",
            stage="swarm",
            attributes={"swarm.candidates": len(arms)},
        ) as s_span:
            results = await asyncio.gather(
                *(_run_candidate(i, mode, critic) for i, (mode, critic) in enumerate(arms))
            )
            winner_score, winner_out, winner_repo, winner_files, winner_diff = max(
                results, key=lambda item: item[0]
            )
            s_span.set_attribute("swarm.winner_score", round(winner_score, 3))
            s_span.set_attribute("swarm.winner_files", ",".join(winner_files))

            # Aggregate total token usage & cost across the whole swarm for honest accounting
            total_usage = TokenUsage()
            total_cost = 0.0
            total_steps = 0
            total_repairs = 0
            for _sc, out, _repo, _files, _diff in results:
                total_usage = total_usage.add(out.usage)
                total_cost += out.cost_usd
                total_steps += out.steps
                total_repairs += out.repairs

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
                    if winner_score >= 500.0
                    else (winner_out.failure_mode or FailureMode.TEST_FAILURE)
                ),
                error=winner_out.error,
            )
            return aggregated, winner_files, winner_diff
    finally:
        for tmp in temp_dirs:
            shutil.rmtree(tmp, ignore_errors=True)

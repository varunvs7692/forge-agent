"""Execution-Guided UCB1 Monte Carlo Tree Search over coding agent branches."""

from __future__ import annotations

import math
import shutil
import tempfile
from dataclasses import dataclass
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


async def run_mcts_tree_search(
    workspace: Path,
    issue_description: str,
    test_command: str,
    provider: LLMProvider,
    sandbox: SandboxBackend,
    tracer: RunTracer,
    cfg: ForgeSettings,
    max_rollouts: int = 4,
) -> tuple[AgentExecutionOutcome, list[str], str, list[dict[str, object]]]:
    """Explore code patches using UCB1 selection + sandbox traceback reflexion backtracking."""
    frontier: list[MCTSNode] = [
        MCTSNode("n_hybrid_critic", RetrievalMode.HYBRID_RRF, True),
        MCTSNode("n_neural_critic", RetrievalMode.NEURAL_RERANK, True),
        MCTSNode("n_bm25_critic", RetrievalMode.BM25, True),
    ]
    temp_dirs: list[Path] = []
    total_usage = TokenUsage()
    total_cost = 0.0
    total_visits = 0
    trace_nodes: list[dict[str, object]] = []

    try:
        for rollout_idx in range(max_rollouts):
            chosen = max(frontier, key=lambda n: _ucb1(n, total_visits))
            tmp = Path(tempfile.mkdtemp(prefix=f"forge_mcts_{rollout_idx}_"))
            temp_dirs.append(tmp)
            repo_copy = tmp / "repo"
            shutil.copytree(
                workspace,
                repo_copy,
                ignore=shutil.ignore_patterns(*IGNORED_DIRS),
            )

            eff_issue = (
                f"{issue_description}\n\n[MCTS Reflexion Hint]\n{chosen.reflection_hint}"
                if chosen.reflection_hint
                else issue_description
            )
            cand_tracer = RunTracer(run_id=f"{tracer.run_id}_mcts{rollout_idx}")
            cand_tools = ToolRegistry(
                run_id=f"{tracer.run_id}_mcts{rollout_idx}",
                workspace=repo_copy,
                retriever=HybridCodeRetriever(repo_copy),
                retrieval_mode=chosen.retrieval_mode,
                sandbox=sandbox,
                approval_broker=ApprovalBroker(ApprovalPolicy(require_hitl=False)),
                tracer=cand_tracer,
                timeout_sec=cfg.sandbox_timeout_sec,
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
                changed_lines = sum(
                    1
                    for ln in diff_txt.splitlines()
                    if (ln.startswith("+") or ln.startswith("-"))
                    and not ln.startswith("+++")
                    and not ln.startswith("---")
                )
                reward = (
                    1.0 - min(0.25, 0.004 * changed_lines)
                    if resolved
                    else (0.15 if diff_txt else 0.0)
                )

                chosen.visits += 1
                chosen.total_reward += reward
                chosen.resolved = resolved
                chosen.outcome = outcome
                chosen.files = sorted(cand_tools.modified_files)
                chosen.diff = diff_txt
                chosen.repo_copy = repo_copy
                total_visits += 1
                total_usage = total_usage.add(outcome.usage)
                total_cost += outcome.cost_usd
                sp.set_attribute("mcts.reward", reward)
                sp.set_attribute("mcts.resolved", resolved)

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
                    # Copy winning patch into primary workspace immediately
                    for rel in chosen.files or []:
                        src = repo_copy / rel
                        if src.exists():
                            dst = workspace / rel
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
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
                    return final_out, chosen.files or [], diff_txt, trace_nodes

                # Failure expansion: spawn child branch carrying traceback hint
                stderr_hint = verify.combined_output[-350:]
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
            for rel in best.files:
                src = best.repo_copy / rel
                if src.exists():
                    dst = workspace / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        return (
            AgentExecutionOutcome(
                failure_mode=FailureMode.NONE if best.resolved else FailureMode.TEST_FAILURE,
                steps=best.outcome.steps if best.outcome else 0,
                repairs=max_rollouts,
                usage=total_usage,
                cost_usd=round(total_cost, 6),
                summary=f"MCTS completed {max_rollouts} rollouts.",
            ),
            best.files or [],
            best.diff,
            trace_nodes,
        )
    finally:
        for d in temp_dirs:
            shutil.rmtree(d, ignore_errors=True)

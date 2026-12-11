"""Role-specialized multi-agent pipeline: Planner -> Retriever -> Author -> Critic -> Repair."""

from __future__ import annotations

from forge_agent.agents.single_agent import AgentExecutionOutcome
from forge_agent.agents.tools import OPENAI_TOOLS, ToolRegistry
from forge_agent.core.models import (
    FailureMode,
    LLMMessage,
    RetrievalMode,
    TokenUsage,
    ToolCall,
)
from forge_agent.core.pricing import estimate_cost_usd
from forge_agent.observability.tracer import RunTracer
from forge_agent.providers.base import LLMProvider
from forge_agent.retrieval.budget import ContextItem, pack_context


async def run_multi_agent(
    issue_description: str,
    test_command: str,
    provider: LLMProvider,
    tools: ToolRegistry,
    tracer: RunTracer,
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID_RRF,
    enable_critic: bool = True,
    max_steps: int = 10,
    max_repairs: int = 2,
    max_cost_usd: float = 0.50,
    max_context_tokens: int = 3500,
) -> AgentExecutionOutcome:
    """Execute staged multi-agent pipeline with AST retrieval and critic-guided repair."""
    total_usage = TokenUsage()
    total_cost = 0.0
    steps = 0
    repairs = 0

    def _over_budget() -> bool:
        return total_cost >= max_cost_usd

    async def _invoke_critic(repair_round: int, test_output: str) -> str:
        nonlocal total_usage, total_cost
        async with tracer.span(
            f"stage.critic_repair_{repair_round}",
            stage="critic",
            attributes={"repair_round": repair_round},
        ) as c_span:
            diff_preview = tools.build_cumulative_diff() or "(none)"
            critic_resp = await provider.complete(
                messages=[
                    LLMMessage(
                        role="system",
                        content=(
                            "You are the Verifier & Critic Agent. Diagnose why the latest patch "
                            "failed tests and give concise instructions to fix it."
                        ),
                    ),
                    LLMMessage(
                        role="user",
                        content=(
                            f"Issue:\n{issue_description}\n\n"
                            f"Current Diff:\n{diff_preview}\n\n"
                            f"Test Output:\n{test_output}"
                        ),
                    ),
                ],
                temperature=0.0,
                max_tokens=512,
                stage="critic",
            )
            c_cost = estimate_cost_usd(critic_resp.model, critic_resp.usage)
            total_usage = total_usage.add(critic_resp.usage)
            total_cost += c_cost
            c_span.record_llm(critic_resp.model, critic_resp.usage, c_cost)
            return critic_resp.content

    # Stage 1: Triage & Planner
    steps += 1
    async with tracer.span("stage.planner", stage="planner") as span:
        repo_summary = tools.retriever.repo_map.render_summary(max_files=20)
        plan_resp = await provider.complete(
            messages=[
                LLMMessage(
                    role="system",
                    content=(
                        "You are the Triage & Planner Agent. Analyze the issue and AST map, "
                        "identify likely files/symbols, and produce a concise fix plan."
                    ),
                ),
                LLMMessage(
                    role="user",
                    content=f"Issue:\n{issue_description}\n\nAST Repo Map:\n{repo_summary}",
                ),
            ],
            temperature=0.0,
            max_tokens=512,
            stage="planner",
        )
        cost = estimate_cost_usd(plan_resp.model, plan_resp.usage)
        total_usage = total_usage.add(plan_resp.usage)
        total_cost += cost
        span.record_llm(plan_resp.model, plan_resp.usage, cost)
        plan_text = plan_resp.content

    if _over_budget():
        return AgentExecutionOutcome(
            summary="Cost budget exceeded after planning.",
            usage=total_usage,
            cost_usd=round(total_cost, 6),
            steps=steps,
            repairs=0,
            failure_mode=FailureMode.BUDGET_EXCEEDED,
        )

    # Stage 2: Repo Retriever + Token-Budget Context Packer
    async with tracer.span(
        "stage.retriever",
        stage="retriever",
        attributes={"retrieval.mode": retrieval_mode.value},
    ) as r_span:
        query = f"{issue_description}\n{plan_text}"
        hits = tools.retriever.search(
            query=query,
            mode=retrieval_mode,
            top_k=5,
            include_tests=False,
        )
        packed = pack_context(
            [ContextItem(path=h.path, content=h.content, score=h.score) for h in hits],
            max_tokens=max_context_tokens,
        )
        r_span.set_attribute("retrieval.included_count", len(packed.included_paths))
        r_span.set_attribute("retrieval.estimated_tokens", packed.estimated_tokens)

    # Stage 3: Baseline failing test capture (grounded traceback)
    baseline_res = await tools.execute(
        ToolCall(id="baseline_test", name="run_tests", arguments={"command": test_command})
    )

    # Stage 4: Patch Author + Stage 5: Verifier & Critic Repair Loop
    author_messages: list[LLMMessage] = [
        LLMMessage(
            role="system",
            content=(
                "You are the Patch Author Agent. Given the Planner guidance, retrieved files, "
                "and baseline test failure output, apply clean minimal fixes via `apply_patch` "
                "and verify with `run_tests`. Never modify test files."
            ),
        ),
        LLMMessage(
            role="user",
            content=(
                f"Issue:\n{issue_description}\n\n"
                f"Planner Notes:\n{plan_text}\n\n"
                f"Retrieved Source Context:\n{packed.rendered}\n\n"
                f"Baseline Test Output:\n{baseline_res.output}\n\n"
                f"Test Command: `{test_command}`"
            ),
        ),
    ]

    summary = ""
    last_failure = FailureMode.NONE
    patch_attempts = 0
    max_author_turns = max(3, max_steps - 1)

    for turn in range(1, max_author_turns + 1):
        if _over_budget():
            return AgentExecutionOutcome(
                summary=summary or "Stopped: cost budget exceeded.",
                usage=total_usage,
                cost_usd=round(total_cost, 6),
                steps=steps,
                repairs=repairs,
                failure_mode=FailureMode.BUDGET_EXCEEDED,
            )

        steps += 1
        async with tracer.span(
            f"stage.author_turn_{turn}",
            stage="author",
            attributes={"turn": turn},
        ) as a_span:
            resp = await provider.complete(
                messages=author_messages,
                tools=OPENAI_TOOLS,
                temperature=0.0,
                stage="author",
            )
            cost = estimate_cost_usd(resp.model, resp.usage)
            total_usage = total_usage.add(resp.usage)
            total_cost += cost
            a_span.record_llm(resp.model, resp.usage, cost)

        author_messages.append(
            LLMMessage(role="assistant", content=resp.content, tool_calls=resp.tool_calls)
        )
        if resp.content:
            summary = resp.content

        if not resp.tool_calls:
            verify_res = await tools.execute(
                ToolCall(
                    id=f"verify_{turn}",
                    name="run_tests",
                    arguments={"command": test_command},
                )
            )
            if verify_res.success:
                return AgentExecutionOutcome(
                    summary=summary or "Patch verified cleanly.",
                    usage=total_usage,
                    cost_usd=round(total_cost, 6),
                    steps=steps,
                    repairs=repairs,
                    failure_mode=FailureMode.NONE,
                )

            last_failure = verify_res.failure_mode
            if not enable_critic or repairs >= max_repairs or _over_budget():
                break

            repairs += 1
            steps += 1
            diag = await _invoke_critic(repairs, verify_res.output)
            author_messages.append(
                LLMMessage(
                    role="user",
                    content=(
                        f"Verification failed (repair round {repairs}/{max_repairs}).\n"
                        f"Critic Diagnosis:\n{diag}\n\n"
                        f"Failing Test Output:\n{verify_res.output}\n"
                        "Apply a refined patch using `apply_patch` and re-run `run_tests`."
                    ),
                )
            )
            continue

        for tc in resp.tool_calls:
            if tc.name == "apply_patch":
                patch_attempts += 1
            res = await tools.execute(tc)
            if not res.success:
                last_failure = res.failure_mode
                if res.failure_mode in {
                    FailureMode.HITL_REJECTED,
                    FailureMode.GUARDRAIL_BLOCKED,
                }:
                    return AgentExecutionOutcome(
                        summary=res.output,
                        usage=total_usage,
                        cost_usd=round(total_cost, 6),
                        steps=steps,
                        repairs=repairs,
                        failure_mode=res.failure_mode,
                        error=res.output,
                    )
            else:
                last_failure = FailureMode.NONE
            author_messages.append(
                LLMMessage(
                    role="tool",
                    name=tc.name,
                    tool_call_id=tc.id,
                    content=res.output,
                )
            )

            if (
                tc.name == "run_tests"
                and not res.success
                and enable_critic
                and patch_attempts > 0
                and repairs < max_repairs
                and not _over_budget()
            ):
                repairs += 1
                steps += 1
                diag = await _invoke_critic(repairs, res.output)
                author_messages.append(
                    LLMMessage(
                        role="user",
                        content=f"Critic Feedback (repair {repairs}/{max_repairs}):\n{diag}",
                    )
                )

    return AgentExecutionOutcome(
        summary=summary,
        usage=total_usage,
        cost_usd=round(total_cost, 6),
        steps=steps,
        repairs=repairs,
        failure_mode=last_failure,
    )

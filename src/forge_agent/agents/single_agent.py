"""Single-agent ReAct baseline loop for direct comparison against multi-agent pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from forge_agent.agents.tools import OPENAI_TOOLS, ToolRegistry
from forge_agent.core.models import FailureMode, LLMMessage, TokenUsage
from forge_agent.core.pricing import estimate_cost_usd
from forge_agent.observability.tracer import RunTracer
from forge_agent.providers.base import LLMProvider


@dataclass
class AgentExecutionOutcome:
    """Internal result returned by single-agent or multi-agent runner."""

    summary: str
    usage: TokenUsage
    cost_usd: float
    steps: int
    repairs: int
    failure_mode: FailureMode
    error: str | None = None


async def run_single_agent(
    issue_description: str,
    test_command: str,
    provider: LLMProvider,
    tools: ToolRegistry,
    tracer: RunTracer,
    max_steps: int = 8,
    max_cost_usd: float = 0.50,
) -> AgentExecutionOutcome:
    """Execute a ReAct single-agent loop with tool calling and budget limits."""
    system_prompt = (
        "You are a disciplined software engineer fixing a bug in a Python repository. "
        "Use tools to locate relevant files, inspect code, apply minimal targeted patches, "
        "and run verification tests. Do not modify test files. Keep patches small and clean."
    )
    messages: list[LLMMessage] = [
        LLMMessage(role="system", content=system_prompt),
        LLMMessage(
            role="user",
            content=(
                f"Issue:\n{issue_description}\n\n"
                f"Verification command: `{test_command}`\n"
                "Inspect the repository, fix the bug, and verify the tests pass."
            ),
        ),
    ]

    total_usage = TokenUsage()
    total_cost = 0.0
    steps = 0
    last_failure = FailureMode.NONE
    summary = ""

    for step in range(1, max_steps + 1):
        if total_cost >= max_cost_usd:
            return AgentExecutionOutcome(
                summary=summary or "Stopped: cost budget exceeded.",
                usage=total_usage,
                cost_usd=round(total_cost, 6),
                steps=steps,
                repairs=0,
                failure_mode=FailureMode.BUDGET_EXCEEDED,
                error=f"Cost ${total_cost:.4f} exceeded budget ${max_cost_usd:.4f}",
            )

        steps += 1
        async with tracer.span(
            f"single_agent.step_{step}",
            stage="single_agent",
            attributes={"step": step},
        ) as span:
            response = await provider.complete(
                messages=messages,
                tools=OPENAI_TOOLS,
                temperature=0.0,
                stage="single_agent",
            )
            step_cost = estimate_cost_usd(response.model, response.usage)
            total_usage = total_usage.add(response.usage)
            total_cost += step_cost
            span.record_llm(response.model, response.usage, step_cost)

        messages.append(
            LLMMessage(
                role="assistant",
                content=response.content,
                tool_calls=response.tool_calls,
            )
        )
        if response.content:
            summary = response.content

        if not response.tool_calls:
            break

        for tc in response.tool_calls:
            result = await tools.execute(tc)
            if not result.success and result.failure_mode != FailureMode.NONE:
                last_failure = result.failure_mode
                if result.failure_mode in {
                    FailureMode.HITL_REJECTED,
                    FailureMode.GUARDRAIL_BLOCKED,
                }:
                    return AgentExecutionOutcome(
                        summary=result.output,
                        usage=total_usage,
                        cost_usd=round(total_cost, 6),
                        steps=steps,
                        repairs=0,
                        failure_mode=result.failure_mode,
                        error=result.output,
                    )
            else:
                last_failure = FailureMode.NONE
            messages.append(
                LLMMessage(
                    role="tool",
                    name=tc.name,
                    tool_call_id=tc.id,
                    content=result.output,
                )
            )

    return AgentExecutionOutcome(
        summary=summary,
        usage=total_usage,
        cost_usd=round(total_cost, 6),
        steps=steps,
        repairs=0,
        failure_mode=last_failure,
    )

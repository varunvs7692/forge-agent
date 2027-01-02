"""Offline rule-guided solver & fault-injection provider for reproducible CI & ablations."""

from __future__ import annotations

import re

from forge_agent.core.models import LLMMessage, LLMResponse, TokenUsage, ToolCall
from forge_agent.providers.replay_rules import _PATCH_RULES, _PatchRule
from forge_agent.retrieval.budget import estimate_tokens


class ReplayCodingProvider:
    """Offline rule-guided solver reading only the context surfaced in conversation messages."""

    def __init__(self, model: str = "replay-solver-v1") -> None:
        self.model = model
        self._call_seq = 0

    def _next_id(self, prefix: str) -> str:
        self._call_seq += 1
        return f"{prefix}_{self._call_seq}"

    def _usage_for(
        self, messages: list[LLMMessage], content: str, tools: list[ToolCall]
    ) -> TokenUsage:
        prompt_tok = sum(estimate_tokens(m.content) + 12 for m in messages)
        tool_tok = sum(estimate_tokens(str(tc.arguments)) for tc in tools)
        comp_tok = max(24, estimate_tokens(content) + tool_tok)
        return TokenUsage(prompt_tokens=prompt_tok, completion_tokens=comp_tok)

    def _extract_visible_paths(self, messages: list[LLMMessage]) -> list[str]:
        joined = "\n".join(m.content for m in messages)
        paths = re.findall(r"pkg/[a-zA-Z0-9_]+\.py", joined)
        seen: list[str] = []
        for p in paths:
            if p not in seen and p != "pkg/__init__.py":
                seen.append(p)
        return seen

    def _find_matching_rule(
        self, corpus: str, applied_corpus: str, has_critic_feedback: bool
    ) -> _PatchRule | None:
        for rule in _PATCH_RULES:
            if rule.stage1_marker and rule.stage1_marker in applied_corpus:
                continue
            if rule.critic_followup and not has_critic_feedback:
                continue
            if rule.match_needle in corpus or rule.match_needle in applied_corpus:
                return rule
        return None

    def _planner_reply(self, messages: list[LLMMessage]) -> LLMResponse:
        issue_line = next(
            (
                m.content.splitlines()[1]
                for m in messages
                if m.role == "user" and len(m.content.splitlines()) > 1
            ),
            "bug fix",
        )
        paths = self._extract_visible_paths(messages)
        reply = (
            f"Plan: Focus search on {', '.join(paths[:3]) or 'pkg/'}. "
            f"Target issue: {issue_line}. Inspect failing tests first, then apply minimal fix."
        )
        return LLMResponse(
            content=reply,
            usage=self._usage_for(messages, reply, []),
            model=self.model,
            latency_ms=8.0,
        )

    def _critic_reply(self, messages: list[LLMMessage], joined: str) -> LLMResponse:
        if "sum(parts) ==" in joined or "10.00" in joined or "100.01" in joined:
            diag = (
                "Root cause: integer floor division drops remainder cents. Use divmod("
                "total_cents, ways) and give +1 cent to the first `remainder` shares."
            )
        elif "record_failure" in joined or "test_circuit_opens" in joined:
            diag = (
                "Root cause: `record_success()` resets `opened_at` but leaves `self.failures`"
                " non-zero, so the next failure trips the breaker. Reset `self.failures = 0`."
            )
        else:
            diag = "Re-check failing assertion edge cases in test output and refine patch."
        return LLMResponse(
            content=diag,
            usage=self._usage_for(messages, diag, []),
            model=self.model,
            latency_ms=7.0,
        )

    def _next_tool_action(
        self,
        messages: list[LLMMessage],
        tool_msgs: list[LLMMessage],
        last_tool: LLMMessage | None,
        has_context: bool,
        stage: str,
    ) -> LLMResponse | None:
        if (
            last_tool is not None
            and last_tool.name == "run_tests"
            and "exit_code=0" in last_tool.content
            and any(m.role == "tool" and m.name == "apply_patch" for m in tool_msgs)
        ):
            summary = "Applied targeted fix and verified all pytest checks pass."
            return LLMResponse(
                content=summary,
                usage=self._usage_for(messages, summary, []),
                model=self.model,
                latency_ms=6.0,
            )

        if (
            last_tool is not None
            and last_tool.name == "apply_patch"
            and "Patched " in last_tool.content
        ):
            tc = ToolCall(
                id=self._next_id("call"),
                name="run_tests",
                arguments={"command": "pytest -q"},
            )
            return LLMResponse(
                content="Running tests to verify the applied patch.",
                tool_calls=[tc],
                usage=self._usage_for(messages, "", [tc]),
                model=self.model,
                latency_ms=5.0,
            )

        if stage == "single_agent" and not any(m.name == "search_code" for m in tool_msgs):
            user_issue = next((m.content for m in messages if m.role == "user"), "fix bug")
            query = " ".join(user_issue.splitlines()[:3])
            tc = ToolCall(
                id=self._next_id("call"),
                name="search_code",
                arguments={"query": query, "top_k": 3},
            )
            return LLMResponse(
                content="Searching repository for relevant source files.",
                tool_calls=[tc],
                usage=self._usage_for(messages, "", [tc]),
                model=self.model,
                latency_ms=6.0,
            )

        if not has_context:
            candidate_paths = self._extract_visible_paths(messages)
            if candidate_paths:
                tc = ToolCall(
                    id=self._next_id("call"),
                    name="read_file_range",
                    arguments={"path": candidate_paths[0], "start_line": 1, "end_line": 120},
                )
                return LLMResponse(
                    content=f"Reading {candidate_paths[0]} to inspect implementation details.",
                    tool_calls=[tc],
                    usage=self._usage_for(messages, "", [tc]),
                    model=self.model,
                    latency_ms=5.0,
                )
        return None

    def _rule_patch_reply(
        self,
        messages: list[LLMMessage],
        joined: str,
        tool_msgs: list[LLMMessage],
        has_critic_feedback: bool,
    ) -> LLMResponse:
        applied_corpus = "\n".join(
            m.content for m in tool_msgs if m.name == "apply_patch" and "Patched " in m.content
        )
        rule = self._find_matching_rule(joined, applied_corpus, has_critic_feedback)
        if rule is not None:
            use_fallback = (
                rule.requires_critic
                and rule.fallback_search is not None
                and rule.fallback_replace is not None
                and not has_critic_feedback
            )
            search_str = rule.fallback_search if use_fallback else rule.search
            replace_str = rule.fallback_replace if use_fallback else rule.replace
            tc = ToolCall(
                id=self._next_id("call"),
                name="apply_patch",
                arguments={
                    "path": rule.file_hint,
                    "search": search_str or rule.search,
                    "replace": replace_str or rule.replace,
                },
            )
            return LLMResponse(
                content=f"Applying targeted fix in {rule.file_hint}.",
                tool_calls=[tc],
                usage=self._usage_for(messages, "", [tc]),
                model=self.model,
                latency_ms=9.0,
            )

        summary = "No additional applicable edits identified."
        return LLMResponse(
            content=summary,
            usage=self._usage_for(messages, summary, []),
            model=self.model,
            latency_ms=5.0,
        )

    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, object]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        stage: str = "agent",
    ) -> LLMResponse:
        """Simulate planning, coding, and critic stages from visible prompt context."""
        del tools, temperature, max_tokens
        joined = "\n".join(m.content for m in messages)

        if stage == "planner":
            return self._planner_reply(messages)
        if stage == "critic":
            return self._critic_reply(messages, joined)

        tool_msgs = [m for m in messages if m.role == "tool"]
        last_tool = tool_msgs[-1] if tool_msgs else None
        has_critic_feedback = any(
            "Critic Feedback" in m.content or "Critic Diagnosis" in m.content for m in messages
        )
        has_context = ("### File:" in joined) or any(
            m.role == "tool" and m.name == "read_file_range" and m.content.startswith("# ")
            for m in messages
        )
        action = self._next_tool_action(messages, tool_msgs, last_tool, has_context, stage)
        if action is not None:
            return action
        return self._rule_patch_reply(messages, joined, tool_msgs, has_critic_feedback)


__all__ = ["_PATCH_RULES", "ReplayCodingProvider", "_PatchRule"]

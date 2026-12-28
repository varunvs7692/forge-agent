"""Offline rule-guided solver & fault-injection provider for reproducible CI & ablations."""

from __future__ import annotations

import re
from dataclasses import dataclass

from forge_agent.core.models import LLMMessage, LLMResponse, TokenUsage, ToolCall
from forge_agent.retrieval.budget import estimate_tokens


@dataclass(frozen=True)
class _PatchRule:
    """Deterministic patch rule matched strictly against source text visible in prompt context."""

    file_hint: str
    match_needle: str
    search: str
    replace: str
    requires_critic: bool = False
    critic_followup: bool = False
    fallback_search: str | None = None
    fallback_replace: str | None = None
    stage1_marker: str | None = None


_PATCH_RULES: tuple[_PatchRule, ...] = (
    _PatchRule(
        file_hint="pkg/paginator.py",
        match_needle="start = max(1, cursor)",
        search=(
            "    start = max(1, cursor)\n"
            "    end = start + limit\n"
            "    slice_items = records[start:end]\n"
            "    has_next = len(records) >= end"
        ),
        replace=(
            "    start = max(0, cursor)\n"
            "    end = start + limit\n"
            "    slice_items = records[start:end]\n"
            "    has_next = len(records) > end"
        ),
    ),
    _PatchRule(
        file_hint="pkg/limiter.py",
        match_needle="self.tokens = self.tokens + elapsed * self.refill_per_sec",
        search=(
            "        if elapsed > 0:\n"
            "            self.tokens = self.tokens + elapsed * self.refill_per_sec\n"
            "            self.last_ts = now\n"
            "        self.tokens -= cost\n"
            "        return self.tokens >= 0"
        ),
        replace=(
            "        if elapsed > 0:\n"
            "            refilled = self.tokens + elapsed * self.refill_per_sec\n"
            "            self.tokens = min(self.capacity, refilled)\n"
            "            self.last_ts = now\n"
            "        if self.tokens < cost:\n"
            "            return False\n"
            "        self.tokens -= cost\n"
            "        return True"
        ),
    ),
    _PatchRule(
        file_hint="pkg/cache.py",
        match_needle="value, _expires = item\n        return value",
        search=(
            "        value, _expires = item\n"
            "        return value"
        ),
        replace=(
            "        value, expires = item\n"
            "        if now >= expires:\n"
            "            del self._data[key]\n"
            "            return None\n"
            "        self._data.move_to_end(key)\n"
            "        return value"
        ),
    ),
    _PatchRule(
        file_hint="pkg/webhook.py",
        match_needle="return header_sig == expected",
        search="    return header_sig == expected",
        replace=(
            "    if abs(now - timestamp) > max_skew_sec:\n"
            "        return False\n"
            "    prefix = 'sha256='\n"
            "    provided = (\n"
            "        header_sig.removeprefix(prefix) if header_sig.startswith(prefix) else ''\n"
            "    )\n"
            "    return bool(provided) and hmac.compare_digest(provided, expected)"
        ),
    ),
    _PatchRule(
        file_hint="pkg/batch.py",
        match_needle="results.append(await worker(item))",
        search=(
            "    sem = asyncio.Semaphore(concurrency)\n"
            "    results: list[R] = []\n\n"
            "    async def _run(item: T) -> None:\n"
            "        async with sem:\n"
            "            results.append(await worker(item))\n\n"
            "    await asyncio.gather(*(_run(it) for it in items))\n"
            "    return results"
        ),
        replace=(
            "    if concurrency <= 0:\n"
            "        raise ValueError('concurrency must be positive')\n"
            "    sem = asyncio.Semaphore(concurrency)\n\n"
            "    async def _run(item: T) -> R:\n"
            "        async with sem:\n"
            "            return await worker(item)\n\n"
            "    return list(await asyncio.gather(*(_run(it) for it in items)))"
        ),
    ),
    _PatchRule(
        file_hint="pkg/query_builder.py",
        match_needle="clauses.append(f\"{key} = '{val}'\")",
        search=(
            "    clauses: list[str] = []\n"
            "    for key, val in sorted(filters.items()):\n"
            "        if key not in ALLOWED_FIELDS:\n"
            "            raise ValueError(f'Unsupported filter: {key}')\n"
            "        clauses.append(f\"{key} = '{val}'\")\n"
            "    where = f\" WHERE {' AND '.join(clauses)}\" if clauses else ''\n"
            "    return f'SELECT id, title FROM tasks{where} ORDER BY id', []"
        ),
        replace=(
            "    clauses: list[str] = []\n"
            "    params: list[str] = []\n"
            "    for key, val in sorted(filters.items()):\n"
            "        if key not in ALLOWED_FIELDS:\n"
            "            raise ValueError(f'Unsupported filter: {key}')\n"
            "        clauses.append(f'{key} = ?')\n"
            "        params.append(val)\n"
            "    where = f\" WHERE {' AND '.join(clauses)}\" if clauses else ''\n"
            "    return f'SELECT id, title FROM tasks{where} ORDER BY id', params"
        ),
    ),
    _PatchRule(
        file_hint="pkg/retry.py",
        match_needle="return 400 <= status_code < 600",
        search=(
            "def is_retryable_status(status_code: int) -> bool:\n"
            "    return 400 <= status_code < 600\n\n"
            "def backoff_delay_sec(\n"
            "    attempt: int, base_sec: float = 0.5, max_sec: float = 10.0\n"
            ") -> float:\n"
            "    if attempt < 0:\n"
            "        raise ValueError('attempt must be >= 0')\n"
            "    return min(max_sec, base_sec * (attempt + 1))"
        ),
        replace=(
            "def is_retryable_status(status_code: int) -> bool:\n"
            "    return status_code in {408, 429} or 500 <= status_code < 600\n\n"
            "def backoff_delay_sec(\n"
            "    attempt: int, base_sec: float = 0.5, max_sec: float = 10.0\n"
            ") -> float:\n"
            "    if attempt < 0:\n"
            "        raise ValueError('attempt must be >= 0')\n"
            "    return min(max_sec, base_sec * (2 ** attempt))"
        ),
    ),
    # Two-stage repair task: initial draft fixes float drift via Decimal;
    # critic catches remainder pennies.
    _PatchRule(
        file_hint="pkg/splitter.py",
        match_needle="raw = float(total_amount) / ways",
        search=(
            "    raw = float(total_amount) / ways\n"
            "    return [Decimal(str(round(raw, 2))) for _ in range(ways)]"
        ),
        replace=(
            "    total_cents = int((Decimal(total_amount) * 100).to_integral_value())\n"
            "    base_cents, remainder = divmod(total_cents, ways)\n"
            "    return [\n"
            "        (Decimal(base_cents + (1 if idx < remainder else 0)) / Decimal(100))"
            ".quantize(Decimal('0.01'))\n"
            "        for idx in range(ways)\n"
            "    ]"
        ),
        requires_critic=True,
        fallback_search=(
            "    raw = float(total_amount) / ways\n"
            "    return [Decimal(str(round(raw, 2))) for _ in range(ways)]"
        ),
        fallback_replace=(
            "    total_cents = int((Decimal(total_amount) * 100).to_integral_value())\n"
            "    base_cents = total_cents // ways\n"
            "    return [Decimal(base_cents) / Decimal(100) for _ in range(ways)]"
        ),
        stage1_marker="base_cents = total_cents // ways",
    ),
    _PatchRule(
        file_hint="pkg/splitter.py",
        match_needle="base_cents = total_cents // ways",
        search=(
            "    base_cents = total_cents // ways\n"
            "    return [Decimal(base_cents) / Decimal(100) for _ in range(ways)]"
        ),
        replace=(
            "    base_cents, remainder = divmod(total_cents, ways)\n"
            "    return [\n"
            "        (Decimal(base_cents + (1 if idx < remainder else 0)) / Decimal(100))"
            ".quantize(Decimal('0.01'))\n"
            "        for idx in range(ways)\n"
            "    ]"
        ),
        critic_followup=True,
    ),
    _PatchRule(
        file_hint="pkg/dag.py",
        match_needle="indeg: dict[str, int] = {}\n    for src, dst in edges:",
        search=(
            "    indeg: dict[str, int] = {}\n"
            "    for src, dst in edges:\n"
            "        adj[src].append(dst)\n"
            "        indeg.setdefault(src, 0)\n"
            "        indeg[dst] = indeg.get(dst, 0) + 1\n"
            "    q = deque(sorted(n for n, d in indeg.items() if d == 0))\n"
            "    order: list[str] = []\n"
            "    while q:\n"
            "        cur = q.popleft()\n"
            "        order.append(cur)\n"
            "        for nxt in sorted(adj[cur]):\n"
            "            indeg[nxt] -= 1\n"
            "            if indeg[nxt] == 0:\n"
            "                q.append(nxt)\n"
            "    return order"
        ),
        replace=(
            "    indeg: dict[str, int] = {node: 0 for node in nodes}\n"
            "    for src, dst in edges:\n"
            "        adj[src].append(dst)\n"
            "        indeg.setdefault(src, 0)\n"
            "        indeg[dst] = indeg.get(dst, 0) + 1\n"
            "    q = deque(sorted(n for n, d in indeg.items() if d == 0))\n"
            "    order: list[str] = []\n"
            "    while q:\n"
            "        cur = q.popleft()\n"
            "        order.append(cur)\n"
            "        for nxt in sorted(adj[cur]):\n"
            "            indeg[nxt] -= 1\n"
            "            if indeg[nxt] == 0:\n"
            "                q.append(nxt)\n"
            "    if len(order) != len(indeg):\n"
            "        raise CycleDetectedError('Cycle detected in dependency graph')\n"
            "    return order"
        ),
    ),
    _PatchRule(
        file_hint="pkg/config_merge.py",
        match_needle="result = base\n    for key, val in override.items():",
        search=(
            "def deep_merge(\n"
            "    base: dict[str, Any], override: dict[str, Any]\n"
            ") -> dict[str, Any]:\n"
            "    result = base\n"
            "    for key, val in override.items():\n"
            "        if isinstance(val, dict) and isinstance(result.get(key), dict):\n"
            "            result[key] = deep_merge(result[key], val)\n"
            "        else:\n"
            "            result[key] = val\n"
            "    return result"
        ),
        replace=(
            "def _clone(value: Any) -> Any:\n"
            "    if isinstance(value, dict):\n"
            "        return {k: _clone(v) for k, v in value.items()}\n"
            "    if isinstance(value, list):\n"
            "        return [_clone(v) for v in value]\n"
            "    return value\n\n"
            "def deep_merge(\n"
            "    base: dict[str, Any], override: dict[str, Any]\n"
            ") -> dict[str, Any]:\n"
            "    result: dict[str, Any] = _clone(base)\n"
            "    for key, val in override.items():\n"
            "        if isinstance(val, dict) and isinstance(result.get(key), dict):\n"
            "            result[key] = deep_merge(result[key], val)\n"
            "        else:\n"
            "            result[key] = _clone(val)\n"
            "    return result"
        ),
    ),
    _PatchRule(
        file_hint="pkg/chunker.py",
        match_needle="step = max(1, chunk_size - overlap)",
        search=(
            "    if not text:\n"
            "        return []\n"
            "    step = max(1, chunk_size - overlap)\n"
            "    return [\n"
            "        text[start : start + chunk_size]\n"
            "        for start in range(0, len(text), step)\n"
            "    ]"
        ),
        replace=(
            "    if chunk_size <= 0:\n"
            "        raise ValueError('chunk_size must be positive')\n"
            "    if overlap < 0 or overlap >= chunk_size:\n"
            "        raise ValueError('overlap must be in [0, chunk_size)')\n"
            "    if not text:\n"
            "        return []\n"
            "    chunks: list[str] = []\n"
            "    step = chunk_size - overlap\n"
            "    start = 0\n"
            "    while start < len(text):\n"
            "        end = min(len(text), start + chunk_size)\n"
            "        chunks.append(text[start:end])\n"
            "        if end >= len(text):\n"
            "            break\n"
            "        start += step\n"
            "    return chunks"
        ),
    ),
    # Two-stage repair task: initial draft fixes allow/threshold; critic catches failures reset.
    _PatchRule(
        file_hint="pkg/breaker.py",
        match_needle="return (now - self.opened_at) < self.cooldown_sec",
        search=(
            "    def allow(self, now: float) -> bool:\n"
            "        if self.opened_at is None:\n"
            "            return True\n"
            "        return (now - self.opened_at) < self.cooldown_sec\n\n"
            "    def record_failure(self, now: float) -> None:\n"
            "        self.failures += 1\n"
            "        if self.failures > self.threshold:\n"
            "            self.opened_at = now\n\n"
            "    def record_success(self) -> None:\n"
            "        self.opened_at = None"
        ),
        replace=(
            "    def allow(self, now: float) -> bool:\n"
            "        if self.opened_at is None:\n"
            "            return True\n"
            "        return (now - self.opened_at) >= self.cooldown_sec\n\n"
            "    def record_failure(self, now: float) -> None:\n"
            "        self.failures += 1\n"
            "        if self.failures >= self.threshold:\n"
            "            self.opened_at = now\n\n"
            "    def record_success(self) -> None:\n"
            "        self.failures = 0\n"
            "        self.opened_at = None"
        ),
        requires_critic=True,
        fallback_search=(
            "    def allow(self, now: float) -> bool:\n"
            "        if self.opened_at is None:\n"
            "            return True\n"
            "        return (now - self.opened_at) < self.cooldown_sec\n\n"
            "    def record_failure(self, now: float) -> None:\n"
            "        self.failures += 1\n"
            "        if self.failures > self.threshold:\n"
            "            self.opened_at = now"
        ),
        fallback_replace=(
            "    def allow(self, now: float) -> bool:\n"
            "        if self.opened_at is None:\n"
            "            return True\n"
            "        return (now - self.opened_at) >= self.cooldown_sec\n\n"
            "    def record_failure(self, now: float) -> None:\n"
            "        self.failures += 1\n"
            "        if self.failures >= self.threshold:\n"
            "            self.opened_at = now"
        ),
        stage1_marker="if self.failures >= self.threshold:",
    ),
    _PatchRule(
        file_hint="pkg/breaker.py",
        match_needle="def record_success(self) -> None:\n        self.opened_at = None",
        search=(
            "    def record_success(self) -> None:\n"
            "        self.opened_at = None"
        ),
        replace=(
            "    def record_success(self) -> None:\n"
            "        self.failures = 0\n"
            "        self.opened_at = None"
        ),
        critic_followup=True,
    ),
)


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

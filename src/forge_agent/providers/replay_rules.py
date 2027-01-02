"""Deterministic patch rules for the offline ReplayCodingProvider."""

from __future__ import annotations

from dataclasses import dataclass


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
            "    start = max(1, cursor)\n    end = start + limit\n"
            "    slice_items = records[start:end]\n    has_next = len(records) >= end"
        ),
        replace=(
            "    start = max(0, cursor)\n    end = start + limit\n"
            "    slice_items = records[start:end]\n    has_next = len(records) > end"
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
        search="        value, _expires = item\n        return value",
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
            ") -> float:\n    if attempt < 0:\n"
            "        raise ValueError('attempt must be >= 0')\n"
            "    return min(max_sec, base_sec * (attempt + 1))"
        ),
        replace=(
            "def is_retryable_status(status_code: int) -> bool:\n"
            "    return status_code in {408, 429} or 500 <= status_code < 600\n\n"
            "def backoff_delay_sec(\n"
            "    attempt: int, base_sec: float = 0.5, max_sec: float = 10.0\n"
            ") -> float:\n    if attempt < 0:\n"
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
            "    if not text:\n        return []\n    step = max(1, chunk_size - overlap)\n"
            "    return [\n        text[start : start + chunk_size]\n"
            "        for start in range(0, len(text), step)\n    ]"
        ),
        replace=(
            "    if chunk_size <= 0:\n        raise ValueError('chunk_size must be positive')\n"
            "    if overlap < 0 or overlap >= chunk_size:\n"
            "        raise ValueError('overlap must be in [0, chunk_size)')\n"
            "    if not text:\n        return []\n    chunks: list[str] = []\n"
            "    step = chunk_size - overlap\n    start = 0\n    while start < len(text):\n"
            "        end = min(len(text), start + chunk_size)\n"
            "        chunks.append(text[start:end])\n        if end >= len(text):\n"
            "            break\n        start += step\n    return chunks"
        ),
    ),
    # Two-stage repair task: initial draft fixes allow/threshold; critic catches failures reset.
    _PatchRule(
        file_hint="pkg/breaker.py",
        match_needle="return (now - self.opened_at) < self.cooldown_sec",
        search=(
            "    def allow(self, now: float) -> bool:\n        if self.opened_at is None:\n"
            "            return True\n        return (now - self.opened_at) < self.cooldown_sec\n\n"
            "    def record_failure(self, now: float) -> None:\n        self.failures += 1\n"
            "        if self.failures > self.threshold:\n            self.opened_at = now\n\n"
            "    def record_success(self) -> None:\n        self.opened_at = None"
        ),
        replace=(
            "    def allow(self, now: float) -> bool:\n        if self.opened_at is None:\n"
            "            return True\n"
            "        return (now - self.opened_at) >= self.cooldown_sec\n\n"
            "    def record_failure(self, now: float) -> None:\n        self.failures += 1\n"
            "        if self.failures >= self.threshold:\n            self.opened_at = now\n\n"
            "    def record_success(self) -> None:\n        self.failures = 0\n"
            "        self.opened_at = None"
        ),
        requires_critic=True,
        fallback_search=(
            "    def allow(self, now: float) -> bool:\n        if self.opened_at is None:\n"
            "            return True\n        return (now - self.opened_at) < self.cooldown_sec\n\n"
            "    def record_failure(self, now: float) -> None:\n        self.failures += 1\n"
            "        if self.failures > self.threshold:\n            self.opened_at = now"
        ),
        fallback_replace=(
            "    def allow(self, now: float) -> bool:\n        if self.opened_at is None:\n"
            "            return True\n"
            "        return (now - self.opened_at) >= self.cooldown_sec\n\n"
            "    def record_failure(self, now: float) -> None:\n        self.failures += 1\n"
            "        if self.failures >= self.threshold:\n            self.opened_at = now"
        ),
        stage1_marker="if self.failures >= self.threshold:",
    ),
    _PatchRule(
        file_hint="pkg/breaker.py",
        match_needle="def record_success(self) -> None:\n        self.opened_at = None",
        search="    def record_success(self) -> None:\n        self.opened_at = None",
        replace=(
            "    def record_success(self) -> None:\n"
            "        self.failures = 0\n        self.opened_at = None"
        ),
        critic_followup=True,
    ),
)

__all__ = ["_PATCH_RULES", "_PatchRule"]

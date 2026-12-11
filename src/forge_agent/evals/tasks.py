"""Curated 12-task self-contained Python engineering benchmark (`forge-bench-v1`)."""

from __future__ import annotations

from forge_agent.core.models import BenchmarkTask


def get_builtin_tasks() -> list[BenchmarkTask]:
    """Return 12 multi-file Python engineering bugfix tasks with failing pytest suites."""
    return [
        BenchmarkTask(
            task_id="task_01_pagination",
            title="Fix cursor pagination boundary and has_next calculation",
            description=(
                "The API pagination helper miscalculates `has_next` when the remaining item count "
                "matches the page size, and returns an empty slice when cursor is zero or negative."
            ),
            difficulty="easy",
            category="api-logic",
            files={
                "pkg/__init__.py": "",
                "pkg/models.py": (
                    "from dataclasses import dataclass\n\n"
                    "@dataclass\n"
                    "class PageResult:\n"
                    "    items: list[str]\n"
                    "    next_cursor: int | None\n"
                    "    has_next: bool\n"
                ),
                "pkg/paginator.py": (
                    "from pkg.models import PageResult\n\n"
                    "def paginate_items(\n"
                    "    records: list[str], cursor: int = 0, limit: int = 10\n"
                    ") -> PageResult:\n"
                    "    if limit <= 0:\n"
                    "        raise ValueError('limit must be positive')\n"
                    "    start = max(1, cursor)\n"
                    "    end = start + limit\n"
                    "    slice_items = records[start:end]\n"
                    "    has_next = len(records) >= end\n"
                    "    next_cursor = end if has_next else None\n"
                    "    return PageResult(\n"
                    "        items=slice_items, next_cursor=next_cursor, has_next=has_next\n"
                    "    )\n"
                ),
                "tests/test_paginator.py": (
                    "from pkg.paginator import paginate_items\n\n"
                    "def test_exact_boundary_pagination():\n"
                    "    items = ['a', 'b', 'c', 'd']\n"
                    "    p1 = paginate_items(items, cursor=0, limit=2)\n"
                    "    assert p1.items == ['a', 'b']\n"
                    "    assert p1.has_next is True\n"
                    "    assert p1.next_cursor == 2\n"
                    "    p2 = paginate_items(items, cursor=2, limit=2)\n"
                    "    assert p2.items == ['c', 'd']\n"
                    "    assert p2.has_next is False\n"
                    "    assert p2.next_cursor is None\n\n"
                    "def test_negative_cursor_clamps_to_zero():\n"
                    "    p = paginate_items(['x', 'y'], cursor=-5, limit=5)\n"
                    "    assert p.items == ['x', 'y']\n"
                    "    assert p.has_next is False\n"
                ),
            },
        ),
        BenchmarkTask(
            task_id="task_02_token_bucket",
            title="Fix token bucket rate limiter refill clamping and cost check",
            description=(
                "Rate limiter fails to clamp tokens at max capacity during refill and allows "
                "requests larger than available tokens instead of rejecting them cleanly."
            ),
            difficulty="easy",
            category="concurrency-rate-limit",
            files={
                "pkg/__init__.py": "",
                "pkg/limiter.py": (
                    "class TokenBucket:\n"
                    "    def __init__(self, capacity: float, refill_per_sec: float) -> None:\n"
                    "        self.capacity = capacity\n"
                    "        self.refill_per_sec = refill_per_sec\n"
                    "        self.tokens = capacity\n"
                    "        self.last_ts = 0.0\n\n"
                    "    def allow(self, now: float, cost: float = 1.0) -> bool:\n"
                    "        if cost <= 0:\n"
                    "            raise ValueError('cost must be positive')\n"
                    "        elapsed = now - self.last_ts\n"
                    "        if elapsed > 0:\n"
                    "            self.tokens = self.tokens + elapsed * self.refill_per_sec\n"
                    "            self.last_ts = now\n"
                    "        self.tokens -= cost\n"
                    "        return self.tokens >= 0\n"
                ),
                "tests/test_limiter.py": (
                    "from pkg.limiter import TokenBucket\n\n"
                    "def test_bucket_clamps_and_rejects_without_consuming():\n"
                    "    b = TokenBucket(capacity=3.0, refill_per_sec=1.0)\n"
                    "    assert b.allow(now=0.0, cost=2.0) is True\n"
                    "    assert b.allow(now=0.5, cost=2.0) is False\n"
                    "    assert b.allow(now=0.5, cost=1.5) is True\n"
                    "    assert b.allow(now=100.0, cost=3.0) is True\n"
                    "    assert b.allow(now=100.0, cost=0.5) is False\n"
                ),
            },
        ),
        BenchmarkTask(
            task_id="task_03_lru_cache",
            title="Fix TTL LRU cache recency update and expired entry eviction",
            description=(
                "TTLCache returns stale expired entries and fails to promote accessed keys "
                "as most-recently-used, causing hot keys to be evicted prematurely."
            ),
            difficulty="medium",
            category="caching",
            files={
                "pkg/__init__.py": "",
                "pkg/cache.py": (
                    "from collections import OrderedDict\n\n"
                    "class TTLCache:\n"
                    "    def __init__(self, maxsize: int, ttl_sec: float) -> None:\n"
                    "        self.maxsize = maxsize\n"
                    "        self.ttl_sec = ttl_sec\n"
                    "        self._data: OrderedDict[str, tuple[object, float]] = OrderedDict()\n\n"
                    "    def put(self, key: str, value: object, now: float) -> None:\n"
                    "        if key in self._data:\n"
                    "            del self._data[key]\n"
                    "        elif len(self._data) >= self.maxsize:\n"
                    "            self._data.popitem(last=False)\n"
                    "        self._data[key] = (value, now + self.ttl_sec)\n\n"
                    "    def get(self, key: str, now: float) -> object | None:\n"
                    "        item = self._data.get(key)\n"
                    "        if item is None:\n"
                    "            return None\n"
                    "        value, _expires = item\n"
                    "        return value\n"
                ),
                "tests/test_cache.py": (
                    "from pkg.cache import TTLCache\n\n"
                    "def test_ttl_expiration_and_lru_promotion():\n"
                    "    c = TTLCache(maxsize=2, ttl_sec=10.0)\n"
                    "    c.put('a', 1, now=0.0)\n"
                    "    c.put('b', 2, now=1.0)\n"
                    "    assert c.get('a', now=2.0) == 1\n"
                    "    c.put('c', 3, now=3.0)\n"
                    "    assert c.get('b', now=3.0) is None\n"
                    "    assert c.get('a', now=4.0) == 1\n"
                    "    assert c.get('a', now=11.0) is None\n"
                ),
            },
        ),
        BenchmarkTask(
            task_id="task_04_hmac_webhook",
            title="Harden webhook signature verification and replay timestamp guard",
            description=(
                "Webhook verifier fails to parse `sha256=` prefix, skips constant-time comparison, "
                "and accepts expired timestamps outside the allowed skew window."
            ),
            difficulty="medium",
            category="security",
            files={
                "pkg/__init__.py": "",
                "pkg/webhook.py": (
                    "import hashlib\n"
                    "import hmac\n\n"
                    "def verify_signature(\n"
                    "    secret: str,\n"
                    "    payload: bytes,\n"
                    "    header_sig: str,\n"
                    "    timestamp: int,\n"
                    "    now: int,\n"
                    "    max_skew_sec: int = 300,\n"
                    ") -> bool:\n"
                    "    signed_msg = f'{timestamp}.'.encode('utf-8') + payload\n"
                    "    key = secret.encode('utf-8')\n"
                    "    expected = hmac.new(key, signed_msg, hashlib.sha256).hexdigest()\n"
                    "    return header_sig == expected\n"
                ),
                "tests/test_webhook.py": (
                    "import hashlib\n"
                    "import hmac\n"
                    "from pkg.webhook import verify_signature\n\n"
                    "def _sign(secret: str, ts: int, payload: bytes) -> str:\n"
                    "    msg = f'{ts}.'.encode('utf-8') + payload\n"
                    "    mac = hmac.new(secret.encode('utf-8'), msg, hashlib.sha256)\n"
                    "    return 'sha256=' + mac.hexdigest()\n\n"
                    "def test_valid_and_expired_signatures():\n"
                    "    body = b'{\"ok\":true}'\n"
                    "    sig = _sign('topsecret', 1000, body)\n"
                    "    assert verify_signature('topsecret', body, sig, 1000, now=1100) is True\n"
                    "    assert verify_signature('topsecret', body, sig, 1000, now=1500) is False\n"
                    "    assert verify_signature('wrong', body, sig, 1000, now=1100) is False\n"
                ),
            },
        ),
        BenchmarkTask(
            task_id="task_05_async_semaphore",
            title="Preserve input order in bounded async batch mapper",
            description=(
                "The async worker pool gathers tasks as they complete instead of preserving "
                "input order, and fails when concurrency limit is non-positive."
            ),
            difficulty="medium",
            category="async",
            files={
                "pkg/__init__.py": "",
                "pkg/batch.py": (
                    "import asyncio\n"
                    "from collections.abc import Awaitable, Callable\n"
                    "from typing import TypeVar\n\n"
                    "T = TypeVar('T')\n"
                    "R = TypeVar('R')\n\n"
                    "async def map_bounded(\n"
                    "    items: list[T],\n"
                    "    worker: Callable[[T], Awaitable[R]],\n"
                    "    concurrency: int = 4,\n"
                    ") -> list[R]:\n"
                    "    sem = asyncio.Semaphore(concurrency)\n"
                    "    results: list[R] = []\n\n"
                    "    async def _run(item: T) -> None:\n"
                    "        async with sem:\n"
                    "            results.append(await worker(item))\n\n"
                    "    await asyncio.gather(*(_run(it) for it in items))\n"
                    "    return results\n"
                ),
                "tests/test_batch.py": (
                    "import asyncio\n"
                    "import pytest\n"
                    "from pkg.batch import map_bounded\n\n"
                    "@pytest.mark.asyncio\n"
                    "async def test_preserves_order_and_bounds_concurrency():\n"
                    "    active = 0\n"
                    "    peak = 0\n\n"
                    "    async def worker(x: int) -> int:\n"
                    "        nonlocal active, peak\n"
                    "        active += 1\n"
                    "        peak = max(peak, active)\n"
                    "        await asyncio.sleep(0.01 * (4 - x))\n"
                    "        active -= 1\n"
                    "        return x * 10\n\n"
                    "    out = await map_bounded([1, 2, 3, 4], worker, concurrency=2)\n"
                    "    assert out == [10, 20, 30, 40]\n"
                    "    assert peak <= 2\n"
                    "    with pytest.raises(ValueError):\n"
                    "        await map_bounded([1], worker, concurrency=0)\n"
                ),
            },
        ),
        BenchmarkTask(
            task_id="task_06_sql_filter",
            title="Parameterize SQL query builder to eliminate SQL injection",
            description=(
                "The repository search query builder formats string filters directly into SQL "
                "instead of returning parameterized placeholders and values."
            ),
            difficulty="medium",
            category="security-db",
            files={
                "pkg/__init__.py": "",
                "pkg/query_builder.py": (
                    "import sqlite3\n\n"
                    "ALLOWED_FIELDS = {'status', 'owner', 'category'}\n\n"
                    "def build_select(filters: dict[str, str]) -> tuple[str, list[str]]:\n"
                    "    clauses: list[str] = []\n"
                    "    for key, val in sorted(filters.items()):\n"
                    "        if key not in ALLOWED_FIELDS:\n"
                    "            raise ValueError(f'Unsupported filter: {key}')\n"
                    "        clauses.append(f\"{key} = '{val}'\")\n"
                    "    where = f\" WHERE {' AND '.join(clauses)}\" if clauses else ''\n"
                    "    return f'SELECT id, title FROM tasks{where} ORDER BY id', []\n\n"
                    "def query_tasks(\n"
                    "    conn: sqlite3.Connection, filters: dict[str, str]\n"
                    ") -> list[tuple[int, str]]:\n"
                    "    sql, params = build_select(filters)\n"
                    "    return conn.execute(sql, params).fetchall()\n"
                ),
                "tests/test_query_builder.py": (
                    "import sqlite3\n"
                    "from pkg.query_builder import build_select, query_tasks\n\n"
                    "def test_parameterized_query_prevents_injection():\n"
                    "    payload = \"open' OR '1'='1\"\n"
                    "    sql, params = build_select({'status': payload})\n"
                    "    assert '?' in sql\n"
                    "    assert \"'1'='1'\" not in sql\n"
                    "    assert params == [payload]\n\n"
                    "    conn = sqlite3.connect(':memory:')\n"
                    "    ddl = 'CREATE TABLE tasks (id INT, title TEXT, status TEXT, owner TEXT)'\n"
                    "    conn.execute(ddl)\n"
                    "    row = \"(1, 'Fix bug', 'open', 'alice')\"\n"
                    "    conn.execute(f'INSERT INTO tasks VALUES {row}')\n"
                    "    assert query_tasks(conn, {'status': payload}) == []\n"
                    "    assert query_tasks(conn, {'status': 'open'}) == [(1, 'Fix bug')]\n"
                ),
            },
        ),
        BenchmarkTask(
            task_id="task_07_retry_policy",
            title="Fix HTTP status retry classification for 429 vs 4xx client errors",
            description=(
                "The retry classifier treats all 4xx status codes as retryable and forgets "
                "exponential scaling across retry attempts."
            ),
            difficulty="easy",
            category="reliability",
            files={
                "pkg/__init__.py": "",
                "pkg/retry.py": (
                    "def is_retryable_status(status_code: int) -> bool:\n"
                    "    return 400 <= status_code < 600\n\n"
                    "def backoff_delay_sec(\n"
                    "    attempt: int, base_sec: float = 0.5, max_sec: float = 10.0\n"
                    ") -> float:\n"
                    "    if attempt < 0:\n"
                    "        raise ValueError('attempt must be >= 0')\n"
                    "    return min(max_sec, base_sec * (attempt + 1))\n"
                ),
                "tests/test_retry.py": (
                    "from pkg.retry import backoff_delay_sec, is_retryable_status\n\n"
                    "def test_status_classification_and_exponential_backoff():\n"
                    "    assert is_retryable_status(429) is True\n"
                    "    assert is_retryable_status(408) is True\n"
                    "    assert is_retryable_status(503) is True\n"
                    "    assert is_retryable_status(400) is False\n"
                    "    assert is_retryable_status(401) is False\n"
                    "    assert backoff_delay_sec(0, base_sec=0.5) == 0.5\n"
                    "    assert backoff_delay_sec(1, base_sec=0.5) == 1.0\n"
                    "    assert backoff_delay_sec(2, base_sec=0.5) == 2.0\n"
                    "    assert backoff_delay_sec(10, base_sec=0.5, max_sec=5.0) == 5.0\n"
                ),
            },
        ),
        BenchmarkTask(
            task_id="task_08_currency_ledger",
            title="Eliminate float rounding drift and distribute remainder pennies fairly",
            description=(
                "Invoice splitter uses binary floats and drops remaining cents when splitting "
                "amounts that do not divide evenly across participants."
            ),
            difficulty="hard",
            category="fintech-precision",
            files={
                "pkg/__init__.py": "",
                "pkg/money.py": (
                    "from decimal import Decimal\n\n"
                    "def to_cents(amount: str | Decimal) -> int:\n"
                    "    return int(Decimal(str(amount)) * 100)\n"
                ),
                "pkg/splitter.py": (
                    "from decimal import Decimal\n\n"
                    "def split_amount(total_amount: str, ways: int) -> list[Decimal]:\n"
                    "    if ways <= 0:\n"
                    "        raise ValueError('ways must be positive')\n"
                    "    raw = float(total_amount) / ways\n"
                    "    return [Decimal(str(round(raw, 2))) for _ in range(ways)]\n"
                ),
                "tests/test_splitter.py": (
                    "from decimal import Decimal\n"
                    "from pkg.splitter import split_amount\n\n"
                    "def test_exact_sum_and_penny_distribution():\n"
                    "    parts = split_amount('10.00', 3)\n"
                    "    assert parts == [Decimal('3.34'), Decimal('3.33'), Decimal('3.33')]\n"
                    "    assert sum(parts) == Decimal('10.00')\n\n"
                    "def test_no_float_drift_on_high_precision_string():\n"
                    "    parts = split_amount('100.01', 4)\n"
                    "    expected = [\n"
                    "        Decimal('25.01'), Decimal('25.00'),\n"
                    "        Decimal('25.00'), Decimal('25.00'),\n"
                    "    ]\n"
                    "    assert parts == expected\n"
                    "    assert sum(parts) == Decimal('100.01')\n"
                ),
            },
        ),
        BenchmarkTask(
            task_id="task_09_dag_topo",
            title="Detect dependency cycles and include isolated nodes in DAG topological sort",
            description=(
                "Task planner omits zero-dependency nodes if not referenced by edges and silently "
                "returns a partial order on cyclic graphs instead of raising CycleDetectedError."
            ),
            difficulty="medium",
            category="algorithms",
            files={
                "pkg/__init__.py": "",
                "pkg/dag.py": (
                    "from collections import defaultdict, deque\n\n"
                    "class CycleDetectedError(ValueError):\n"
                    "    pass\n\n"
                    "def topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]:\n"
                    "    adj: dict[str, list[str]] = defaultdict(list)\n"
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
                    "    return order\n"
                ),
                "tests/test_dag.py": (
                    "import pytest\n"
                    "from pkg.dag import CycleDetectedError, topo_sort\n\n"
                    "def test_includes_isolated_nodes_and_orders_edges():\n"
                    "    nodes = ['build', 'lint', 'test', 'docs']\n"
                    "    order = topo_sort(nodes, [('build', 'test')])\n"
                    "    assert set(order) == {'build', 'lint', 'test', 'docs'}\n"
                    "    assert order.index('build') < order.index('test')\n\n"
                    "def test_raises_on_cycle():\n"
                    "    with pytest.raises(CycleDetectedError):\n"
                    "        topo_sort(['a', 'b'], [('a', 'b'), ('b', 'a')])\n"
                ),
            },
        ),
        BenchmarkTask(
            task_id="task_10_json_patch",
            title="Prevent in-place mutation during nested dictionary merge",
            description=(
                "Config deep_merge mutates the base dictionary in-place and leaks nested dict "
                "references back into caller state."
            ),
            difficulty="easy",
            category="data-structures",
            files={
                "pkg/__init__.py": "",
                "pkg/config_merge.py": (
                    "from typing import Any\n\n"
                    "def deep_merge(\n"
                    "    base: dict[str, Any], override: dict[str, Any]\n"
                    ") -> dict[str, Any]:\n"
                    "    result = base\n"
                    "    for key, val in override.items():\n"
                    "        if isinstance(val, dict) and isinstance(result.get(key), dict):\n"
                    "            result[key] = deep_merge(result[key], val)\n"
                    "        else:\n"
                    "            result[key] = val\n"
                    "    return result\n"
                ),
                "tests/test_config_merge.py": (
                    "from pkg.config_merge import deep_merge\n\n"
                    "def test_merge_does_not_mutate_inputs():\n"
                    "    base = {'model': {'name': 'gpt', 'params': {'temp': 0.2}}}\n"
                    "    override = {'model': {'params': {'temp': 0.0}}, 'extra': {'k': 1}}\n"
                    "    merged = deep_merge(base, override)\n"
                    "    merged['extra']['k'] = 99\n"
                    "    assert base['model']['params']['temp'] == 0.2\n"
                    "    assert override['extra']['k'] == 1\n"
                    "    assert merged['model']['name'] == 'gpt'\n"
                ),
            },
        ),
        BenchmarkTask(
            task_id="task_11_chunk_splitter",
            title="Fix overlapping text chunker step bug and validation",
            description=(
                "Document chunker stalls when overlap equals chunk_size and repeats final tail "
                "fragment unnecessarily."
            ),
            difficulty="medium",
            category="rag-chunking",
            files={
                "pkg/__init__.py": "",
                "pkg/chunker.py": (
                    "def chunk_text(\n"
                    "    text: str, chunk_size: int = 100, overlap: int = 20\n"
                    ") -> list[str]:\n"
                    "    if not text:\n"
                    "        return []\n"
                    "    step = max(1, chunk_size - overlap)\n"
                    "    return [\n"
                    "        text[start : start + chunk_size]\n"
                    "        for start in range(0, len(text), step)\n"
                    "    ]\n"
                ),
                "tests/test_chunker.py": (
                    "import pytest\n"
                    "from pkg.chunker import chunk_text\n\n"
                    "def test_chunk_overlap_terminates_cleanly():\n"
                    "    chunks = chunk_text('abcdefghij', chunk_size=4, overlap=2)\n"
                    "    assert chunks == ['abcd', 'cdef', 'efgh', 'ghij']\n\n"
                    "def test_invalid_overlap_raises():\n"
                    "    with pytest.raises(ValueError):\n"
                    "        chunk_text('hello', chunk_size=4, overlap=4)\n"
                    "    with pytest.raises(ValueError):\n"
                    "        chunk_text('hello', chunk_size=0, overlap=0)\n"
                ),
            },
        ),
        BenchmarkTask(
            task_id="task_12_circuit_breaker",
            title="Fix half-open recovery and failure threshold reset in CircuitBreaker",
            description=(
                "The resilience circuit breaker allows requests too early before cooldown elapses "
                "and fails to reset failure count when a half-open probe succeeds."
            ),
            difficulty="hard",
            category="resilience",
            files={
                "pkg/__init__.py": "",
                "pkg/breaker.py": (
                    "class StateCircuitBreaker:\n"
                    "    def __init__(\n"
                    "        self, threshold: int = 3, cooldown_sec: float = 10.0\n"
                    "    ) -> None:\n"
                    "        self.threshold = threshold\n"
                    "        self.cooldown_sec = cooldown_sec\n"
                    "        self.failures = 0\n"
                    "        self.opened_at: float | None = None\n\n"
                    "    def allow(self, now: float) -> bool:\n"
                    "        if self.opened_at is None:\n"
                    "            return True\n"
                    "        return (now - self.opened_at) < self.cooldown_sec\n\n"
                    "    def record_failure(self, now: float) -> None:\n"
                    "        self.failures += 1\n"
                    "        if self.failures > self.threshold:\n"
                    "            self.opened_at = now\n\n"
                    "    def record_success(self) -> None:\n"
                    "        self.opened_at = None\n"
                ),
                "tests/test_breaker.py": (
                    "from pkg.breaker import StateCircuitBreaker\n\n"
                    "def test_circuit_opens_at_threshold_and_resets_after_cooldown():\n"
                    "    cb = StateCircuitBreaker(threshold=2, cooldown_sec=5.0)\n"
                    "    cb.record_failure(now=1.0)\n"
                    "    assert cb.allow(now=1.5) is True\n"
                    "    cb.record_failure(now=2.0)\n"
                    "    assert cb.allow(now=3.0) is False\n"
                    "    assert cb.allow(now=7.0) is True\n"
                    "    cb.record_success()\n"
                    "    cb.record_failure(now=8.0)\n"
                    "    assert cb.allow(now=8.1) is True\n"
                ),
            },
        ),
    ]

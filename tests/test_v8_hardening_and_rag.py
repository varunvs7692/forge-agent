"""Tests for middleware hardening, SSE lifecycle/bounds, query validation, and RAG_BENCH_URL."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from forge_agent.agents.tools import ToolRegistry
from forge_agent.api.app import _MAX_EVENTS_PER_RUN, _MAX_RUN_HISTORY, create_app
from forge_agent.api.telemetry_middleware import (
    _MAX_TRACKED_CLIENTS,
    PrometheusMetricsRegistry,
    SecurityAndMetricsMiddleware,
    _escape_prom_label,
)
from forge_agent.core.config import ForgeSettings
from forge_agent.core.models import (
    AgentMode,
    FailureMode,
    RetrievalMode,
    RunMetrics,
    ToolCall,
)
from forge_agent.observability.store import TelemetryStore
from forge_agent.observability.tracer import RunTracer
from forge_agent.retrieval.hybrid_retriever import HybridCodeRetriever
from forge_agent.retrieval.rag_bench_client import RagBenchClient
from forge_agent.sandbox.hitl import ApprovalBroker
from forge_agent.sandbox.runner import LocalWorktreeSandbox


def test_prometheus_thread_safety_and_label_escaping() -> None:
    reg = PrometheusMetricsRegistry('svc"1\nline\\test')
    threads = []
    per_thread = 200

    def _worker() -> None:
        for _ in range(per_thread):
            reg.inc_auth_rejection()
            reg.inc_rate_limited()

    for _ in range(8):
        t = threading.Thread(target=_worker)
        threads.append(t)
        t.start()
    for t in threads:
        t.join()

    assert reg.auth_rejections == 1600
    assert reg.rate_limited == 1600

    reg.observe_request("BREW", '/bad"path\n\r\\x', 418, 0.05)
    rendered = reg.render_prometheus(extra_gauges={"custom_gauge": 3})
    assert 'method="OTHER"' in rendered
    assert 'path="/bad\\"path\\n\\r\\\\x"' in rendered
    assert 'service="svc\\"1\\nline\\\\test"' in rendered
    assert 'security_auth_rejections_total{service="svc\\"1\\nline\\\\test"} 1600' in rendered
    assert 'security_rate_limited_total{service="svc\\"1\\nline\\\\test"} 1600' in rendered
    assert _escape_prom_label('a"b\\c\nd\re') == 'a\\"b\\\\c\\nd\\re'


def test_rate_limiter_prunes_stale_clients_and_handles_zero_rpm(tmp_path: Path) -> None:
    reg = PrometheusMetricsRegistry("forge-agent")
    mw = SecurityAndMetricsMiddleware(app=object(), registry=reg, rate_limit_rpm=5)
    old_ts = time.monotonic() - 120.0
    for idx in range(_MAX_TRACKED_CLIENTS + 5):
        mw._hits[f"10.0.0.{idx}"] = deque([old_ts])
    mw._hits["active-client"] = deque([time.monotonic()])
    mw._prune_stale_clients(time.monotonic())
    assert list(mw._hits.keys()) == ["active-client"]

    # Zero rpm rejects immediately without crashing
    app = create_app(ForgeSettings(db_path=tmp_path / "zero.db", rate_limit_rpm=0))
    client = TestClient(app)
    res = client.get("/api/tasks")
    assert res.status_code == 429
    assert res.headers["Retry-After"] == "60"
    prom = client.get("/metrics")
    assert 'security_rate_limited_total{service="forge-agent"} 1' in prom.text


def test_query_param_lower_and_upper_bounds(tmp_path: Path) -> None:
    app = create_app(ForgeSettings(db_path=tmp_path / "bounds.db"))
    client = TestClient(app)

    assert client.get("/api/runs?limit=0").status_code == 422
    assert client.get("/api/runs?limit=-5").status_code == 422
    assert client.get("/api/runs?limit=201").status_code == 422
    assert client.get("/api/runs?limit=1").status_code == 200

    assert client.get("/api/swebench-lite?limit=0").status_code == 422
    assert client.get("/api/swebench-lite?limit=-1").status_code == 422
    assert client.get("/api/swebench-lite?limit=16").status_code == 422

    assert client.post("/api/swebench-localize?limit=0").status_code == 422
    assert client.post("/api/swebench-localize?limit=-1").status_code == 422
    assert client.post("/api/swebench-localize?limit=9").status_code == 422

    assert client.post("/api/research/run?limit=0").status_code == 422
    assert client.post("/api/research/run?limit=-1").status_code == 422
    assert client.post("/api/research/run?limit=51").status_code == 422


@pytest.mark.asyncio
async def test_sse_unknown_historical_error_and_bounds(tmp_path: Path) -> None:
    db_path = tmp_path / "sse.db"
    store = TelemetryStore(db_path)
    hist_run = RunMetrics(
        run_id="run_historical_01",
        task_id="task_01",
        mode=AgentMode.MULTI_AGENT,
        retrieval_mode=RetrievalMode.HYBRID_RRF,
        model="replay-solver-v1",
        resolved=True,
        failure_mode=FailureMode.NONE,
    )
    store.save_run(hist_run)

    app = create_app(ForgeSettings(db_path=db_path))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Unknown run_id returns 404 immediately (does not hang or allocate queue)
        missing = await asyncio.wait_for(
            client.get("/api/runs/does_not_exist/events"), timeout=2.0
        )
        assert missing.status_code == 404

        # Historical SQLite-only run_id emits terminal run_complete and closes immediately
        hist = await asyncio.wait_for(
            client.get("/api/runs/run_historical_01/events"), timeout=2.0
        )
        assert hist.status_code == 200
        assert "event: run_complete" in hist.text
        assert '"historical": true' in hist.text

        # Unknown task_id run emits error event and closes cleanly when fetched after exit
        bad = await client.post("/api/runs", json={"task_id": "no_such_task"})
        assert bad.status_code == 200
        bad_run_id = bad.json()["run_id"]
        await asyncio.sleep(0.05)
        bad_sse = await asyncio.wait_for(
            client.get(f"/api/runs/{bad_run_id}/events"), timeout=2.0
        )
        assert bad_sse.status_code == 200
        assert "event: error" in bad_sse.text
        assert "Unknown task_id" in bad_sse.text

        # If run_workspace_task returns PROVIDER_ERROR without emitting run_complete,
        # app still emits terminal error so SSE terminates cleanly.
        async def _fake_crash(*args: Any, **kwargs: Any) -> tuple[RunMetrics, list[Any]]:
            await asyncio.sleep(0.02)
            return (
                RunMetrics(
                    run_id=kwargs["run_id"],
                    task_id="t",
                    mode=AgentMode.MULTI_AGENT,
                    retrieval_mode=RetrievalMode.HYBRID_RRF,
                    model="m",
                    resolved=False,
                    failure_mode=FailureMode.PROVIDER_ERROR,
                    error="provider boom",
                ),
                [],
            )

        with patch("forge_agent.api.app.run_workspace_task", side_effect=_fake_crash):
            started = await client.post("/api/runs", json={"task_id": "task_08_currency_ledger"})
            crash_id = started.json()["run_id"]
            crash_sse = await asyncio.wait_for(
                client.get(f"/api/runs/{crash_id}/events"), timeout=2.0
            )
            assert crash_sse.status_code == 200
            assert "event: error" in crash_sse.text
            assert "provider boom" in crash_sse.text

        # Trigger > _MAX_RUN_HISTORY runs and verify API stays responsive and oldest evicts cleanly
        created_ids: list[str] = []
        for idx in range(_MAX_RUN_HISTORY + 5):
            r = await client.post("/api/runs", json={"task_id": f"missing_{idx}"})
            assert r.status_code == 200
            created_ids.append(r.json()["run_id"])
        await asyncio.sleep(0.1)
        # Oldest failed run (never persisted in SQLite) should be evicted from bounded run_history
        evicted = await asyncio.wait_for(
            client.get(f"/api/runs/{created_ids[0]}/events"), timeout=2.0
        )
        assert evicted.status_code == 404
        # Newest run is still buffered in run_history
        newest = await asyncio.wait_for(
            client.get(f"/api/runs/{created_ids[-1]}/events"), timeout=2.0
        )
        assert newest.status_code == 200
        assert "event: error" in newest.text

    # Sanity check per-run history event cap constant is sane
    assert _MAX_EVENTS_PER_RUN >= 100


def test_rag_bench_settings_aliases_and_url_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAG_BENCH_URL", raising=False)
    monkeypatch.delenv("FORGE_RAG_BENCH_URL", raising=False)
    monkeypatch.delenv("RAG_BENCH_API_KEY", raising=False)
    monkeypatch.delenv("FORGE_RAG_BENCH_API_KEY", raising=False)
    assert ForgeSettings().rag_bench_url is None
    assert RagBenchClient.from_settings(ForgeSettings(rag_bench_url="   ")) is None

    monkeypatch.setenv("RAG_BENCH_URL", "http://127.0.0.1:8001/")
    assert ForgeSettings().rag_bench_url == "http://127.0.0.1:8001/"
    monkeypatch.setenv("FORGE_RAG_BENCH_URL", "http://override:9001")
    assert ForgeSettings().rag_bench_url == "http://override:9001"
    assert ForgeSettings(rag_bench_url="http://direct:8002").rag_bench_url == "http://direct:8002"

    monkeypatch.setenv("RAG_BENCH_API_KEY", "fallback-key")
    assert ForgeSettings().rag_bench_api_key == "fallback-key"
    monkeypatch.setenv("FORGE_RAG_BENCH_API_KEY", "forge-key")
    assert ForgeSettings().rag_bench_api_key == "forge-key"
    assert ForgeSettings(rag_bench_api_key="direct-key").rag_bench_api_key == "direct-key"

    for bad_url in ("file:///etc/passwd", "ftp://example.com", "http://", "http://bad host:8001"):
        with pytest.raises(ValueError):
            RagBenchClient(bad_url)


@pytest.mark.asyncio
async def test_rag_bench_client_tool_and_api_offline(tmp_path: Path) -> None:
    captured: list[httpx.Request] = []

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "query": "retry backoff",
                "answer": "Use exponential backoff.",
                "citations": [
                    {
                        "chunk_id": "c1",
                        "doc_id": "runbook_retries",
                        "heading_path": "Retries > Backoff",
                        "score": 0.91,
                        "excerpt": "Wait 2^n seconds between retries.",
                    }
                ],
            },
        )

    rag_client = RagBenchClient(
        base_url="http://rag-bench.local:8001/",
        api_key="rag-secret",
        transport=httpx.MockTransport(_ok_handler),
    )

    # Short query (<2 chars) short-circuits without hitting upstream
    assert await rag_client.query("x") == []
    assert captured == []

    hits = await rag_client.query("retry backoff", top_k=99)
    assert len(hits) == 1
    assert hits[0].doc_id == "runbook_retries"
    assert captured[0].headers["authorization"] == "Bearer rag-secret"
    body = json.loads(captured[0].content.decode("utf-8"))
    assert body["top_k"] == 12
    assert str(captured[0].url) == "http://rag-bench.local:8001/api/query"

    # Malformed upstream JSON raises ValueError
    bad_client = RagBenchClient(
        base_url="http://rag-bench.local:8001",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, json={"citations": "not-a-list"})
        ),
    )
    with pytest.raises(ValueError, match="citations"):
        await bad_client.query("hello world")

    # ToolRegistry: default (None) stays pure local; configured augments; failing degrades
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "retries.py").write_text("def retry_backoff():\n    return 2\n", encoding="utf-8")
    retriever = HybridCodeRetriever(ws)
    tracer = RunTracer(run_id="r1")

    default_tools = ToolRegistry(
        run_id="r1",
        workspace=ws,
        retriever=retriever,
        retrieval_mode=RetrievalMode.HYBRID_RRF,
        sandbox=LocalWorktreeSandbox(),
        approval_broker=ApprovalBroker(),
        tracer=tracer,
    )
    res_default = await default_tools.execute(
        ToolCall(id="c1", name="search_code", arguments={"query": "retry backoff"})
    )
    assert res_default.success
    parsed_default = json.loads(res_default.output)
    assert isinstance(parsed_default, list)
    assert "rag_bench_status" not in res_default.metadata

    rag_tools = ToolRegistry(
        run_id="r2",
        workspace=ws,
        retriever=retriever,
        retrieval_mode=RetrievalMode.HYBRID_RRF,
        sandbox=LocalWorktreeSandbox(),
        approval_broker=ApprovalBroker(),
        tracer=tracer,
        rag_bench_client=rag_client,
    )
    res_rag = await rag_tools.execute(
        ToolCall(id="c2", name="search_code", arguments={"query": "retry backoff"})
    )
    assert res_rag.success
    parsed_rag = json.loads(res_rag.output)
    assert "results" in parsed_rag and "external_docs" in parsed_rag
    assert res_rag.metadata["rag_bench_status"] == "ok"
    assert res_rag.metadata["paths"] == ["retries.py"]

    down_client = RagBenchClient(
        base_url="http://rag-bench.local:8001",
        transport=httpx.MockTransport(lambda _req: httpx.Response(503)),
    )
    down_tools = ToolRegistry(
        run_id="r3",
        workspace=ws,
        retriever=retriever,
        retrieval_mode=RetrievalMode.HYBRID_RRF,
        sandbox=LocalWorktreeSandbox(),
        approval_broker=ApprovalBroker(),
        tracer=tracer,
        rag_bench_client=down_client,
    )
    res_down = await down_tools.execute(
        ToolCall(id="c3", name="search_code", arguments={"query": "retry backoff"})
    )
    assert res_down.success
    assert isinstance(json.loads(res_down.output), list)
    assert res_down.metadata["rag_bench_status"] == "unavailable"

    empty_client = RagBenchClient(
        base_url="http://rag-bench.local:8001",
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={"citations": []})),
    )
    empty_tools = ToolRegistry(
        run_id="r4",
        workspace=ws,
        retriever=retriever,
        retrieval_mode=RetrievalMode.HYBRID_RRF,
        sandbox=LocalWorktreeSandbox(),
        approval_broker=ApprovalBroker(),
        tracer=tracer,
        rag_bench_client=empty_client,
    )
    res_empty = await empty_tools.execute(
        ToolCall(id="c4", name="search_code", arguments={"query": "retry backoff"})
    )
    assert res_empty.success
    assert res_empty.metadata["rag_bench_status"] == "empty"

    # API endpoint behavior: disabled (503), enabled (200), upstream failure (502), validation (422)
    app_disabled = create_app(ForgeSettings(db_path=tmp_path / "d.db"))
    tc_disabled = TestClient(app_disabled)
    assert tc_disabled.get("/health").json()["rag_bench"] == "disabled"
    assert tc_disabled.post("/api/rag/query", json={"query": "retry backoff"}).status_code == 503

    app_enabled = create_app(
        ForgeSettings(db_path=tmp_path / "e.db"),
        rag_bench_client=rag_client,
    )
    tc_enabled = TestClient(app_enabled)
    assert tc_enabled.get("/health").json()["rag_bench"] == "enabled"
    assert tc_enabled.post("/api/rag/query", json={"query": "x"}).status_code == 422
    assert tc_enabled.post("/api/rag/query", json={"query": "retry", "top_k": 0}).status_code == 422
    ok_resp = tc_enabled.post("/api/rag/query", json={"query": "retry backoff"})
    assert ok_resp.status_code == 200
    assert ok_resp.json()["count"] == 1

    app_down = create_app(
        ForgeSettings(db_path=tmp_path / "f.db"),
        rag_bench_client=down_client,
    )
    tc_down = TestClient(app_down)
    assert tc_down.post("/api/rag/query", json={"query": "retry backoff"}).status_code == 502

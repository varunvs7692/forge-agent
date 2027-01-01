"""Tests for middleware hardening, SSE lifecycle/bounds, query validation, and RAG_BENCH_URL."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import deque
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import PlainTextResponse

from forge_agent.agents.tools import ToolRegistry
from forge_agent.api.app import (
    _MAX_EVENTS_PER_RUN,
    _MAX_QUEUE_SIZE,
    _MAX_QUEUES_PER_RUN,
    _MAX_RUN_HISTORY,
    _MAX_TRACKED_RUN_QUEUES,
    create_app,
)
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
    help_lines = [line for line in rendered.splitlines() if line.startswith("# HELP ")]
    assert len(help_lines) == 2
    assert 'svc"1 line\\\\test' in help_lines[0]
    assert 'method="OTHER"' in rendered
    assert 'path="/bad\\"path\\n\\r\\\\x"' in rendered
    assert 'service="svc\\"1\\nline\\\\test"' in rendered
    assert 'security_auth_rejections_total{service="svc\\"1\\nline\\\\test"} 1600' in rendered
    assert 'security_rate_limited_total{service="svc\\"1\\nline\\\\test"} 1600' in rendered
    assert _escape_prom_label('a"b\\c\nd\re') == 'a\\"b\\\\c\\nd\\re'
    with pytest.raises(ValueError, match="Invalid Prometheus metric name"):
        reg.render_prometheus(extra_gauges={"bad metric\ninject": 1})


def test_rate_limiter_prunes_stale_clients_and_handles_zero_rpm(tmp_path: Path) -> None:
    async def _ok(_req: Request) -> PlainTextResponse:
        return PlainTextResponse("ok")

    async def _run_mw_request(mw: SecurityAndMetricsMiddleware, host: str) -> int:
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "path": "/api/ping",
            "raw_path": b"/api/ping",
            "query_string": b"",
            "headers": [],
            "client": (host, 12345),
        }

        async def _recv() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        status_holder: dict[str, int] = {}

        async def _send(msg: MutableMapping[str, Any]) -> None:
            if msg["type"] == "http.response.start":
                status_holder["code"] = int(msg["status"])

        await mw(scope, _recv, _send)
        return status_holder["code"]

    reg = PrometheusMetricsRegistry("forge-agent")
    mw = SecurityAndMetricsMiddleware(app=object(), registry=reg, rate_limit_rpm=5)
    old_ts = time.monotonic() - 120.0
    for idx in range(_MAX_TRACKED_CLIENTS + 5):
        mw._hits[f"10.0.0.{idx}"] = deque([old_ts])
    mw._hits["active-client"] = deque([time.monotonic()])
    mw._prune_stale_clients(time.monotonic())
    assert list(mw._hits.keys()) == ["active-client"]

    # Zero rpm rejects immediately without crashing or growing _hits
    zero_reg = PrometheusMetricsRegistry("forge-agent")
    zero_app = Starlette()
    zero_app.add_route("/api/ping", _ok)
    zero_mw = SecurityAndMetricsMiddleware(app=zero_app, registry=zero_reg, rate_limit_rpm=0)
    assert asyncio.run(_run_mw_request(zero_mw, "198.51.100.1")) == 429
    assert len(zero_mw._hits) == 0
    assert zero_reg.rate_limited == 1

    # Keep end-to-end app zero-rpm test too
    app = create_app(ForgeSettings(db_path=tmp_path / "zero.db", rate_limit_rpm=0))
    client = TestClient(app)
    res = client.get("/api/tasks")
    assert res.status_code == 429
    assert res.headers["Retry-After"] == "60"
    prom = client.get("/metrics")
    assert 'security_rate_limited_total{service="forge-agent"} 1' in prom.text

    # Saturated active client table (> _MAX_TRACKED_CLIENTS) fails closed without unbounded growth
    sat_reg = PrometheusMetricsRegistry("forge-agent")
    sat_app = Starlette()
    sat_app.add_route("/api/ping", _ok)
    sat_mw = SecurityAndMetricsMiddleware(app=sat_app, registry=sat_reg, rate_limit_rpm=5)
    now_ts = time.monotonic()
    for idx in range(_MAX_TRACKED_CLIENTS):
        sat_mw._hits[f"192.0.2.{idx}"] = deque([now_ts])

    assert asyncio.run(_run_mw_request(sat_mw, "203.0.113.99")) == 429
    assert len(sat_mw._hits) == _MAX_TRACKED_CLIENTS
    assert asyncio.run(_run_mw_request(sat_mw, "192.0.2.0")) == 200
    assert sat_reg.rate_limited == 1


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

        with patch("forge_agent.api.state.run_workspace_task", side_effect=_fake_crash):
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


@pytest.mark.asyncio
async def test_sse_concurrent_caps_backpressure_and_cancellation(tmp_path: Path) -> None:
    app = create_app(ForgeSettings(db_path=tmp_path / "sse_live.db", rate_limit_rpm=1000))
    gates: dict[str, asyncio.Event] = {}
    sinks: dict[str, Any] = {}
    started_events: dict[str, asyncio.Event] = {}
    crash_mode: dict[str, str] = {}

    async def _paused_task(*args: Any, **kwargs: Any) -> tuple[RunMetrics, list[Any]]:
        rid = kwargs["run_id"]
        sink = kwargs["event_sink"]
        sinks[rid] = sink
        gate = asyncio.Event()
        gates[rid] = gate
        started_ev = started_events.setdefault(rid, asyncio.Event())
        started_ev.set()
        sink({"type": "span_start", "run_id": rid, "name": "boot"})
        await gate.wait()
        mode = crash_mode.get(rid, "ok")
        if mode == "raise":
            raise RuntimeError("hard crash")
        if mode == "cancel":
            raise asyncio.CancelledError()
        sink({"type": "run_complete", "run_id": rid, "resolved": True, "failure_mode": "none"})
        return (
            RunMetrics(
                run_id=rid,
                task_id="t",
                mode=AgentMode.MULTI_AGENT,
                retrieval_mode=RetrievalMode.HYBRID_RRF,
                model="m",
                resolved=True,
                failure_mode=FailureMode.NONE,
            ),
            [],
        )

    async def _open_sse(
        run_id: str,
    ) -> tuple[int, list[bytes], asyncio.Event, asyncio.Task[None]]:
        status_ready = asyncio.Event()
        status_holder: dict[str, int] = {}
        chunks: list[bytes] = []
        disconnect = asyncio.Event()
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "path": f"/api/runs/{run_id}/events",
            "raw_path": f"/api/runs/{run_id}/events".encode(),
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 50000),
        }

        async def _receive() -> dict[str, Any]:
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def _send(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.start":
                status_holder["code"] = int(message["status"])
                status_ready.set()
            elif message["type"] == "http.response.body":
                body = message.get("body", b"")
                if body:
                    chunks.append(body)

        task = asyncio.create_task(app(scope, _receive, _send))
        await asyncio.wait_for(status_ready.wait(), timeout=2.0)
        return status_holder["code"], chunks, disconnect, task

    with patch("forge_agent.api.state.run_workspace_task", side_effect=_paused_task):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1) Per-run cap: 16 concurrent SSE subscribers accepted, 17th returns 429
            r = await client.post("/api/runs", json={"task_id": "task_08_currency_ledger"})
            run_id = r.json()["run_id"]
            await asyncio.sleep(0.05)

            streams = [await _open_sse(run_id) for _ in range(_MAX_QUEUES_PER_RUN)]
            assert all(s[0] == 200 for s in streams)

            code_17, _c17, d17, t17 = await _open_sse(run_id)
            assert code_17 == 429
            d17.set()
            await asyncio.wait_for(t17, timeout=2.0)

            # Disconnecting one stream frees its slot (verifies finally cleanup)
            streams[0][2].set()
            await asyncio.wait_for(streams[0][3], timeout=2.0)
            await asyncio.sleep(0.02)
            replacement = await _open_sse(run_id)
            assert replacement[0] == 200
            streams[0] = replacement

            # Emit > max queue size and > max history events, then complete
            for idx in range(_MAX_QUEUE_SIZE + 25):
                sinks[run_id]({"type": "span_start", "run_id": run_id, "name": f"ev_{idx}"})
            gates[run_id].set()

            for _code, chunks, disc, task in streams:
                await asyncio.wait_for(task, timeout=3.0)
                disc.set()
                joined = b"".join(chunks).decode("utf-8")
                assert "event: run_complete" in joined
                assert f"ev_{_MAX_QUEUE_SIZE + 24}" in joined

            # History replay is bounded to _MAX_EVENTS_PER_RUN and retains terminal run_complete
            replay = await asyncio.wait_for(
                client.get(f"/api/runs/{run_id}/events"), timeout=2.0
            )
            assert replay.status_code == 200
            assert "ev_0" not in replay.text
            assert f"ev_{_MAX_QUEUE_SIZE + 24}" in replay.text
            assert "event: run_complete" in replay.text

            # 2) Unhandled exception inside run_workspace_task emits terminal error
            r_err = await client.post("/api/runs", json={"task_id": "task_08_currency_ledger"})
            err_id = r_err.json()["run_id"]
            await asyncio.sleep(0.05)
            crash_mode[err_id] = "raise"
            code_err, chunks_err, disc_err, task_err = await _open_sse(err_id)
            assert code_err == 200
            gates[err_id].set()
            await asyncio.wait_for(task_err, timeout=2.0)
            disc_err.set()
            err_text = b"".join(chunks_err).decode("utf-8")
            assert "event: error" in err_text
            assert "hard crash" in err_text

            # 3) CancelledError inside run_workspace_task emits terminal error
            r_can = await client.post("/api/runs", json={"task_id": "task_08_currency_ledger"})
            can_id = r_can.json()["run_id"]
            await asyncio.sleep(0.05)
            crash_mode[can_id] = "cancel"
            code_can, chunks_can, disc_can, task_can = await _open_sse(can_id)
            assert code_can == 200
            gates[can_id].set()
            await asyncio.wait_for(task_can, timeout=2.0)
            disc_can.set()
            can_text = b"".join(chunks_can).decode("utf-8")
            assert "event: error" in can_text
            assert "terminated before completion" in can_text

            # 4) Global tracked-run cap: 128 distinct active runs open, 129th returns 429
            held_ids: list[str] = []
            held_streams: list[tuple[int, list[bytes], asyncio.Event, asyncio.Task[None]]] = []
            try:
                for _ in range(_MAX_TRACKED_RUN_QUEUES):
                    resp = await client.post(
                        "/api/runs", json={"task_id": "task_08_currency_ledger"}
                    )
                    held_ids.append(resp.json()["run_id"])
                await asyncio.sleep(0.1)
                for hid in held_ids:
                    s = await _open_sse(hid)
                    assert s[0] == 200
                    held_streams.append(s)

                r_extra = await client.post(
                    "/api/runs", json={"task_id": "task_08_currency_ledger"}
                )
                extra_id = r_extra.json()["run_id"]
                await asyncio.sleep(0.05)
                code_extra, _ce, de, te = await _open_sse(extra_id)
                assert code_extra == 429
                de.set()
                await asyncio.wait_for(te, timeout=2.0)
                gates[extra_id].set()
            finally:
                for hid in held_ids:
                    if hid in gates:
                        gates[hid].set()
                for _code, _chunks, disc, task in held_streams:
                    disc.set()
                    await asyncio.wait_for(task, timeout=5.0)


def test_rag_bench_settings_aliases_and_url_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RAG_BENCH_URL", raising=False)
    monkeypatch.delenv("FORGE_RAG_BENCH_URL", raising=False)
    monkeypatch.delenv("RAG_BENCH_API_KEY", raising=False)
    monkeypatch.delenv("FORGE_RAG_BENCH_API_KEY", raising=False)
    assert ForgeSettings().rag_bench_url is None
    assert RagBenchClient.from_settings(ForgeSettings(rag_bench_url="   ")) is None

    env_file = tmp_path / ".env"
    env_file.write_text(
        "RAG_BENCH_URL=http://127.0.0.1:8001\nRAG_BENCH_API_KEY=env-file-key\n",
        encoding="utf-8",
    )
    from_env_file = ForgeSettings(_env_file=env_file)  # type: ignore[call-arg]
    assert from_env_file.rag_bench_url == "http://127.0.0.1:8001"
    assert from_env_file.rag_bench_api_key == "env-file-key"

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

    for bad_url in (
        "file:///etc/passwd",
        "ftp://example.com",
        "http://",
        "http://:8001",
        "http://bad host:8001",
        "http://host:8001?foo=bar",
        "http://host:8001#frag",
        "http://host:notaport",
    ):
        with pytest.raises(ValueError):
            RagBenchClient(bad_url)

    for bad_timeout in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="timeout_sec"):
            RagBenchClient("http://127.0.0.1:8001", timeout_sec=bad_timeout)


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

    # Bool or non-finite scores coerce safely to 0.0
    weird_score_client = RagBenchClient(
        base_url="http://rag-bench.local:8001",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                content=b'{"citations":[{"doc_id":"d1","score":true},{"doc_id":"d2","score":NaN}]}',
                headers={"content-type": "application/json"},
            )
        ),
    )
    weird_hits = await weird_score_client.query("hello world")
    assert [h.score for h in weird_hits] == [0.0, 0.0]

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
    assert tc_enabled.post("/api/rag/query", json={"query": "   "}).status_code == 422
    assert (
        tc_enabled.post(
            "/api/rag/query", json={"query": "retry backoff", "strategy": "bogus"}
        ).status_code
        == 422
    )
    assert tc_enabled.post("/api/rag/query", json={"query": "retry", "top_k": 0}).status_code == 422
    ok_resp = tc_enabled.post(
        "/api/rag/query", json={"query": "  retry backoff  ", "strategy": "hybrid_rrf"}
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["count"] == 1

    app_down = create_app(
        ForgeSettings(db_path=tmp_path / "f.db"),
        rag_bench_client=down_client,
    )
    tc_down = TestClient(app_down)
    assert tc_down.post("/api/rag/query", json={"query": "retry backoff"}).status_code == 502

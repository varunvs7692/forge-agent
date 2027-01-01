"""FastAPI application wiring SSE streaming, HITL approvals, traces, and ablation routes."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from sse_starlette.sse import EventSourceResponse

from forge_agent import __version__
from forge_agent.api.schemas import (
    AblationRunRequest,
    ApprovalDecisionPayload,
    RagQueryPayload,
    StartRunRequest,
    _resolve_confined_dir,
)
from forge_agent.api.state import (
    _MAX_EVENTS_PER_RUN,
    _MAX_QUEUE_SIZE,
    _MAX_QUEUES_PER_RUN,
    _MAX_RUN_HISTORY,
    _MAX_TRACKED_RUN_QUEUES,
    _AppState,
)
from forge_agent.api.telemetry_middleware import (
    PrometheusMetricsRegistry,
    SecurityAndMetricsMiddleware,
)
from forge_agent.core.config import ForgeSettings, get_settings
from forge_agent.core.models import ApprovalRequest, RunMetrics
from forge_agent.retrieval.rag_bench_client import RagBenchClient


def create_app(
    settings: ForgeSettings | None = None,
    rag_bench_client: RagBenchClient | None = None,
) -> FastAPI:
    """Construct and configure the Forge Agent FastAPI application."""
    cfg = settings or get_settings()
    state = _AppState(cfg=cfg, rag_bench_client=rag_bench_client)

    app = FastAPI(
        title="Forge Agent",
        version=__version__,
        description=(
            "Multi-agent coding pipeline with OTel, Prometheus, Auth/RateLimit, and HITL gates."
        ),
    )
    metrics_registry = PrometheusMetricsRegistry("forge-agent")
    app.add_middleware(
        SecurityAndMetricsMiddleware,
        registry=metrics_registry,
        api_key=cfg.api_key,
        rate_limit_rpm=cfg.rate_limit_rpm,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials="*" not in cfg.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        return state.dashboard()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return state.health()

    @app.get("/api/tasks")
    async def list_tasks() -> list[dict[str, str]]:
        return state.list_tasks()

    @app.post("/api/runs")
    async def start_run(req: StartRunRequest) -> dict[str, str]:
        return await state.start_run(req)

    @app.get("/api/runs")
    async def list_runs(
        limit: Annotated[int, Query(ge=1, le=200)] = 30,
    ) -> list[RunMetrics]:
        return state.store.list_runs(limit=limit)

    @app.get("/api/runs/{run_id}")
    async def get_run_detail(run_id: str) -> dict[str, Any]:
        return state.get_run_detail(run_id)

    @app.get("/api/runs/{run_id}/events")
    async def stream_run_events(run_id: str) -> EventSourceResponse:
        return await state.stream_run_events(run_id)

    @app.get("/api/approvals")
    async def list_pending_approvals() -> list[ApprovalRequest]:
        return state.list_pending_approvals()

    @app.post("/api/approvals/{request_id}")
    async def submit_approval(request_id: str, payload: ApprovalDecisionPayload) -> dict[str, Any]:
        return state.submit_approval(request_id, payload)

    @app.post("/api/benchmarks/ablate")
    async def run_ablation(req: AblationRunRequest) -> dict[str, Any]:
        return await state.run_ablation(req)

    @app.get("/api/benchmarks/latest")
    async def get_latest_ablation() -> dict[str, Any]:
        return state.get_latest_ablation()

    @app.get("/api/polyglot-map")
    async def polyglot_map(workspace_path: str = ".") -> dict[str, Any]:
        return state.polyglot_map(workspace_path)

    @app.get("/api/swebench-lite")
    async def swebench_lite_endpoint(
        limit: Annotated[int, Query(ge=1, le=15)] = 6,
    ) -> dict[str, Any]:
        return state.swebench_lite(limit)

    @app.post("/api/swebench-localize")
    async def swebench_localize_endpoint(
        limit: Annotated[int, Query(ge=1, le=8)] = 4,
    ) -> dict[str, Any]:
        return state.swebench_localize(limit)

    @app.post("/api/rag/query")
    async def rag_query_endpoint(payload: RagQueryPayload) -> dict[str, Any]:
        return await state.rag_query(payload)

    @app.get("/api/research/summary")
    async def get_research_summary_endpoint() -> dict[str, Any]:
        return state.get_research_summary()

    @app.post("/api/research/run")
    async def run_research_endpoint(
        limit: Annotated[int, Query(ge=1, le=50)] = 12,
    ) -> dict[str, Any]:
        return await state.run_research(limit)

    return app


__all__ = [
    "AblationRunRequest",
    "ApprovalDecisionPayload",
    "RagQueryPayload",
    "StartRunRequest",
    "_MAX_EVENTS_PER_RUN",
    "_MAX_QUEUE_SIZE",
    "_MAX_QUEUES_PER_RUN",
    "_MAX_RUN_HISTORY",
    "_MAX_TRACKED_RUN_QUEUES",
    "_AppState",
    "_resolve_confined_dir",
    "create_app",
]

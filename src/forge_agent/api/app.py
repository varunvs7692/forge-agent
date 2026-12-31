"""FastAPI application with SSE run streaming, HITL approvals, traces, and ablation endpoints."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import tempfile
import uuid
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, StringConstraints
from sse_starlette.sse import EventSourceResponse

from forge_agent import __version__
from forge_agent.agents.orchestrator import materialize_task_workspace, run_workspace_task
from forge_agent.api.telemetry_middleware import (
    PrometheusMetricsRegistry,
    SecurityAndMetricsMiddleware,
)
from forge_agent.core.config import ForgeSettings, get_settings
from forge_agent.core.models import (
    AblationReport,
    AgentMode,
    ApprovalRequest,
    RetrievalMode,
    RunMetrics,
)
from forge_agent.evals.runner import render_ablation_markdown, run_ablation_study
from forge_agent.evals.swebench import evaluate_swebench_localization, fetch_swebench_lite
from forge_agent.evals.tasks import get_builtin_tasks
from forge_agent.observability.store import TelemetryStore
from forge_agent.research import (
    PersistentReflexionMemory,
    evaluate_verifier_heldout,
    generate_candidate_dataset,
    load_research_summary,
    run_memory_ablation,
    run_test_time_scaling_study,
    save_research_section,
)
from forge_agent.retrieval.rag_bench_client import RagBenchClient
from forge_agent.retrieval.treesitter_map import build_polyglot_pagerank_map
from forge_agent.sandbox.guardrails import SENSITIVE_PATH_PATTERNS
from forge_agent.sandbox.hitl import ApprovalBroker, ApprovalPolicy

STATIC_INDEX = Path(__file__).parent / "static" / "index.html"
_EXTRA_BLOCKED_SEGMENTS = (".ssh", ".aws", ".gnupg", "/etc/", "/root/")
_MAX_RUN_HISTORY = 128
_MAX_EVENTS_PER_RUN = 500
_MAX_QUEUES_PER_RUN = 16
_MAX_QUEUE_SIZE = 500
_MAX_TRACKED_RUN_QUEUES = 128
_TERMINAL_EVENT_TYPES = frozenset({"run_complete", "error"})


def _resolve_confined_dir(raw_path: str, allowed_root: Path) -> Path:
    """Confine a requested workspace path strictly inside `allowed_root`."""
    if "\x00" in raw_path:
        raise HTTPException(status_code=400, detail="Invalid workspace path: contains NUL byte.")
    normalized = raw_path.strip().replace("\\", "/").lower()
    for pat in (*SENSITIVE_PATH_PATTERNS, *_EXTRA_BLOCKED_SEGMENTS):
        if pat in normalized:
            raise HTTPException(status_code=403, detail=f"Blocked sensitive path pattern: {pat}")

    root_real = os.path.realpath(str(allowed_root))
    root_prefix = root_real if root_real.endswith(os.sep) else root_real + os.sep
    try:
        expanded = os.path.expanduser(raw_path)
        joined = expanded if os.path.isabs(expanded) else os.path.join(root_real, expanded)
        candidate_real = os.path.realpath(joined)
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid workspace directory: {raw_path}"
        ) from exc
    if candidate_real != root_real and not candidate_real.startswith(root_prefix):
        raise HTTPException(
            status_code=403,
            detail="Path escapes allowed workspace root.",
        )
    candidate = Path(candidate_real)
    try:
        rel = candidate.relative_to(Path(root_real))
    except ValueError as exc:
        raise HTTPException(
            status_code=403,
            detail="Path escapes allowed workspace root.",
        ) from exc
    rel_lower = rel.as_posix().lower()
    for pat in SENSITIVE_PATH_PATTERNS:
        if pat in rel_lower:
            raise HTTPException(status_code=403, detail=f"Blocked sensitive path pattern: {pat}")
    if not candidate.exists() or not candidate.is_dir():
        raise HTTPException(status_code=400, detail=f"Invalid workspace directory: {raw_path}")
    return candidate


class StartRunRequest(BaseModel):
    """Payload to trigger an agent run against a builtin benchmark task or local workspace."""

    task_id: str | None = "task_08_currency_ledger"
    workspace_path: str | None = None
    issue_description: str | None = None
    test_command: str = "pytest -q"
    mode: AgentMode = AgentMode.MULTI_AGENT
    retrieval_mode: RetrievalMode | None = None
    require_hitl: bool = False
    hitl_line_threshold: int = 1


class ApprovalDecisionPayload(BaseModel):
    """Human decision payload for a pending HITL approval request."""

    approved: bool
    reviewer: str = "operator"
    comment: str = ""


class AblationRunRequest(BaseModel):
    """Parameters for launching an ablation benchmark via API."""

    limit: int = Field(default=12, ge=1, le=50)
    concurrency: int = Field(default=3, ge=1, le=8)


_RagStrategy = Literal[
    "bm25",
    "dense",
    "hybrid_rrf",
    "hybrid_rrf_rerank",
    "graph_hybrid_rrf",
    "colbert_maxsim",
    "neural_colbert_maxsim",
    "neural_bge_crossencoder",
    "contextual_hyde_crossencoder",
]


class RagQueryPayload(BaseModel):
    """Optional knowledge query forwarded to rag-bench when RAG_BENCH_URL is set."""

    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2)]
    top_k: int = Field(default=5, ge=1, le=12)
    strategy: _RagStrategy = "hybrid_rrf_rerank"
    use_cache: bool = True


class _AppState:
    """Mutable runtime state and route handlers backing a FastAPI app instance."""

    def __init__(
        self,
        cfg: ForgeSettings,
        rag_bench_client: RagBenchClient | None,
    ) -> None:
        self.cfg = cfg
        self.store = TelemetryStore(cfg.db_path)
        self.workspace_root = (cfg.allowed_workspace_root or Path.cwd()).resolve()
        self.builtin_tasks = {t.task_id: t for t in get_builtin_tasks()}
        self.active_rag_bench = (
            rag_bench_client if rag_bench_client is not None else RagBenchClient.from_settings(cfg)
        )
        self.run_queues: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}
        self.run_history: OrderedDict[str, deque[dict[str, Any]]] = OrderedDict()
        self.active_runs: set[str] = set()
        self.background_tasks: set[asyncio.Task[Any]] = set()
        self.active_brokers: dict[str, ApprovalBroker] = {}

    def ensure_run_history(self, run_id: str) -> deque[dict[str, Any]]:
        if run_id in self.run_history:
            self.run_history.move_to_end(run_id)
            return self.run_history[run_id]
        bucket: deque[dict[str, Any]] = deque(maxlen=_MAX_EVENTS_PER_RUN)
        self.run_history[run_id] = bucket
        while len(self.run_history) > _MAX_RUN_HISTORY:
            evict_key = next(
                (k for k in self.run_history if k not in self.active_runs and k != run_id),
                None,
            )
            if evict_key is None:
                evict_key = next(iter(self.run_history))
                if evict_key == run_id:
                    break
            self.run_history.pop(evict_key, None)
        return bucket

    def publish_event(self, run_id: str, event: dict[str, Any]) -> None:
        history = self.ensure_run_history(run_id)
        history.append(event)
        for q in list(self.run_queues.get(run_id, ())):
            if q.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    q.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(event)

    def dashboard(self) -> HTMLResponse:
        if not STATIC_INDEX.exists():
            return HTMLResponse("<h1>Forge Agent API</h1>", status_code=200)
        return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))

    def health(self) -> dict[str, str]:
        return {
            "status": "ok",
            "provider": self.cfg.provider,
            "model": self.cfg.model,
            "sandbox": self.cfg.sandbox_backend,
            "rag_bench": "enabled" if self.active_rag_bench is not None else "disabled",
        }

    def list_tasks(self) -> list[dict[str, str]]:
        return [
            {
                "task_id": t.task_id,
                "title": t.title,
                "difficulty": t.difficulty,
                "category": t.category,
                "description": t.description,
            }
            for t in self.builtin_tasks.values()
        ]

    def _prepare_run_target(
        self,
        run_id: str,
        req: StartRunRequest,
        validated_workspace: Path | None,
    ) -> tuple[Path, str, str, str, Path | None] | None:
        if validated_workspace is not None:
            issue = req.issue_description or "Diagnose and fix failing tests."
            return (
                validated_workspace,
                issue,
                f"workspace:{validated_workspace.name}",
                req.test_command,
                None,
            )
        task = self.builtin_tasks.get(req.task_id or "")
        if task is None:
            self.publish_event(
                run_id,
                {"type": "error", "run_id": run_id, "message": f"Unknown task_id: {req.task_id}"},
            )
            return None
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"forge_api_{run_id}_"))
        materialize_task_workspace(task, tmp_dir)
        issue = f"{task.title}\n\n{task.description}"
        return tmp_dir, issue, task.task_id, task.test_command, tmp_dir

    def _finalize_run(
        self,
        run_id: str,
        *,
        tmp_dir: Path | None = None,
        message: str = "Run terminated before completion.",
    ) -> None:
        history = self.run_history.get(run_id, ())
        if not any(ev.get("type") in _TERMINAL_EVENT_TYPES for ev in history):
            self.publish_event(run_id, {"type": "error", "run_id": run_id, "message": message})
        self.active_runs.discard(run_id)
        self.active_brokers.pop(run_id, None)
        self.run_queues.pop(run_id, None)
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    async def _execute_run(
        self,
        run_id: str,
        req: StartRunRequest,
        validated_workspace: Path | None,
        broker: ApprovalBroker,
    ) -> None:
        tmp_dir: Path | None = None
        saw_terminal = False

        def _emit(ev: dict[str, Any]) -> None:
            nonlocal saw_terminal
            if ev.get("type") in _TERMINAL_EVENT_TYPES:
                saw_terminal = True
            self.publish_event(run_id, ev)

        try:
            target = self._prepare_run_target(run_id, req, validated_workspace)
            if target is None:
                saw_terminal = True
                return
            workspace, issue, task_id, test_cmd, tmp_dir = target
            metrics, _spans = await run_workspace_task(
                workspace=workspace,
                issue_description=issue,
                task_id=task_id,
                test_command=test_cmd,
                mode=req.mode,
                retrieval_mode=req.retrieval_mode,
                store=self.store,
                approval_broker=broker,
                settings=self.cfg,
                run_id=run_id,
                event_sink=_emit,
                rag_bench_client=self.active_rag_bench,
            )
            if not saw_terminal:
                _emit(
                    {
                        "type": "error",
                        "run_id": run_id,
                        "failure_mode": metrics.failure_mode.value,
                        "message": metrics.error or "Run ended without completion event.",
                    }
                )
        except Exception as exc:
            if not saw_terminal:
                _emit({"type": "error", "run_id": run_id, "message": f"Run failed: {exc}"})
        finally:
            self._finalize_run(run_id, tmp_dir=tmp_dir)

    async def start_run(self, req: StartRunRequest) -> dict[str, str]:
        validated_workspace = (
            _resolve_confined_dir(req.workspace_path, self.workspace_root)
            if req.workspace_path
            else None
        )
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        self.active_runs.add(run_id)
        self.ensure_run_history(run_id)

        async def _on_hitl(apr: ApprovalRequest) -> None:
            self.publish_event(
                run_id,
                {
                    "type": "approval_required",
                    "run_id": run_id,
                    "request": apr.model_dump(mode="json"),
                },
            )

        broker = ApprovalBroker(
            policy=ApprovalPolicy(
                require_hitl=req.require_hitl,
                line_threshold=req.hitl_line_threshold,
            ),
            on_request=_on_hitl,
        )
        self.active_brokers[run_id] = broker
        bg = asyncio.create_task(self._execute_run(run_id, req, validated_workspace, broker))
        self.background_tasks.add(bg)

        def _on_bg_done(task: asyncio.Task[Any]) -> None:
            self.background_tasks.discard(task)
            if run_id in self.active_runs:
                msg = (
                    "Run cancelled before starting."
                    if task.cancelled()
                    else "Run terminated before completion."
                )
                self._finalize_run(run_id, message=msg)

        bg.add_done_callback(_on_bg_done)
        return {"run_id": run_id, "status": "running"}

    def get_run_detail(self, run_id: str) -> dict[str, Any]:
        run = self.store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        spans = self.store.get_spans(run_id)
        return {
            "run": run.model_dump(mode="json"),
            "spans": [s.model_dump(mode="json") for s in spans],
        }

    async def _historical_events(
        self, run_id: str, stored_run: RunMetrics
    ) -> AsyncIterator[dict[str, str]]:
        payload = {
            "type": "run_complete",
            "run_id": run_id,
            "resolved": stored_run.resolved,
            "failure_mode": stored_run.failure_mode.value,
            "historical": True,
            "run": stored_run.model_dump(mode="json"),
        }
        yield {"event": "run_complete", "data": json.dumps(payload)}

    async def _replay_events(self, snapshot: list[dict[str, Any]]) -> AsyncIterator[dict[str, str]]:
        for event in snapshot:
            yield {"event": str(event.get("type", "message")), "data": json.dumps(event)}
            if event.get("type") in _TERMINAL_EVENT_TYPES:
                break

    async def _live_events(
        self,
        run_id: str,
        snapshot: list[dict[str, Any]],
        q: asyncio.Queue[dict[str, Any]],
    ) -> AsyncIterator[dict[str, str]]:
        try:
            for event in snapshot:
                yield {"event": str(event.get("type", "message")), "data": json.dumps(event)}
                if event.get("type") in _TERMINAL_EVENT_TYPES:
                    return
            while True:
                event = await q.get()
                yield {"event": str(event.get("type", "message")), "data": json.dumps(event)}
                if event.get("type") in _TERMINAL_EVENT_TYPES:
                    break
        finally:
            queues = self.run_queues.get(run_id)
            if queues is not None:
                if q in queues:
                    queues.remove(q)
                if not queues:
                    self.run_queues.pop(run_id, None)

    async def stream_run_events(self, run_id: str) -> EventSourceResponse:
        in_history = run_id in self.run_history
        is_active = run_id in self.active_runs
        if not in_history and not is_active:
            stored_run = await asyncio.to_thread(self.store.get_run, run_id)
            if stored_run is None:
                raise HTTPException(status_code=404, detail="Run not found")
            return EventSourceResponse(self._historical_events(run_id, stored_run))

        snapshot = list(self.run_history.get(run_id, ()))
        if any(ev.get("type") in _TERMINAL_EVENT_TYPES for ev in snapshot) or not is_active:
            return EventSourceResponse(self._replay_events(snapshot))

        existing_queues = self.run_queues.get(run_id, [])
        if len(existing_queues) >= _MAX_QUEUES_PER_RUN:
            raise HTTPException(
                status_code=429,
                detail="Too many concurrent event streams for this run.",
            )
        if run_id not in self.run_queues and len(self.run_queues) >= _MAX_TRACKED_RUN_QUEUES:
            raise HTTPException(status_code=429, detail="Too many concurrent event streams.")

        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=_MAX_QUEUE_SIZE)
        self.run_queues.setdefault(run_id, []).append(q)
        return EventSourceResponse(self._live_events(run_id, snapshot, q))

    def list_pending_approvals(self) -> list[ApprovalRequest]:
        pending: list[ApprovalRequest] = []
        for broker in self.active_brokers.values():
            pending.extend(broker.list_pending())
        return pending

    def submit_approval(self, request_id: str, payload: ApprovalDecisionPayload) -> dict[str, Any]:
        for run_id, broker in self.active_brokers.items():
            try:
                decision = broker.submit_decision(
                    request_id=request_id,
                    approved=payload.approved,
                    reviewer=payload.reviewer,
                    comment=payload.comment,
                )
                self.publish_event(
                    run_id,
                    {
                        "type": "approval_decided",
                        "run_id": run_id,
                        "decision": decision.model_dump(mode="json"),
                    },
                )
                return decision.model_dump(mode="json")
            except KeyError:
                continue
        raise HTTPException(status_code=404, detail="Pending approval request not found")

    async def run_ablation(self, req: AblationRunRequest) -> dict[str, Any]:
        tasks = list(self.builtin_tasks.values())[: req.limit]
        report = await run_ablation_study(
            tasks=tasks,
            store=self.store,
            settings=self.cfg,
            concurrency=req.concurrency,
        )
        return {
            "report": report.model_dump(mode="json"),
            "markdown": render_ablation_markdown(report),
        }

    def get_latest_ablation(self) -> dict[str, Any]:
        report: AblationReport | None = self.store.get_latest_ablation_report()
        if report is None:
            return {"report": None, "markdown": ""}
        return {
            "report": report.model_dump(mode="json"),
            "markdown": render_ablation_markdown(report),
        }

    def polyglot_map(self, workspace_path: str) -> dict[str, Any]:
        confined = _resolve_confined_dir(workspace_path, self.workspace_root)
        pmap = build_polyglot_pagerank_map(confined)
        top_ranked = sorted(pmap.pagerank_scores.items(), key=lambda kv: -kv[1])[:12]
        return {
            "languages": pmap.languages_detected,
            "files_indexed": len(pmap.symbols_by_file),
            "cross_file_edges": len(pmap.edges),
            "top_pagerank": [{"path": p, "score": s} for p, s in top_ranked],
        }

    def swebench_lite(self, limit: int) -> dict[str, Any]:
        tasks = fetch_swebench_lite(limit=limit)
        return {
            "count": len(tasks),
            "tasks": [
                {
                    "task_id": t.task_id,
                    "repo": t.category,
                    "description": t.description[:280],
                }
                for t in tasks
            ],
        }

    def swebench_localize(self, limit: int) -> dict[str, Any]:
        rows = evaluate_swebench_localization(
            limit=limit,
            modes=(RetrievalMode.BM25, RetrievalMode.HYBRID_RRF, RetrievalMode.NEURAL_RERANK),
        )
        return {"summaries": [asdict(r) for r in rows]}

    async def rag_query(self, payload: RagQueryPayload) -> dict[str, Any]:
        if self.active_rag_bench is None:
            raise HTTPException(
                status_code=503,
                detail="Optional RAG_BENCH_URL is not configured.",
            )
        try:
            hits = await self.active_rag_bench.query(
                query=payload.query,
                top_k=payload.top_k,
                strategy=payload.strategy,
                use_cache=payload.use_cache,
            )
        except (httpx.HTTPError, ValueError) as exc:
            raise HTTPException(
                status_code=502,
                detail=f"rag-bench upstream error: {exc}",
            ) from exc
        return {
            "source": "rag_bench",
            "count": len(hits),
            "results": [h.model_dump(mode="json") for h in hits],
        }

    def get_research_summary(self) -> dict[str, Any]:
        summary = load_research_summary(self.cfg.db_path)
        memory = PersistentReflexionMemory(self.cfg.db_path)
        return {"reflexion_lessons_count": memory.count(), **summary}

    async def run_research(self, limit: int) -> dict[str, Any]:
        tasks = list(self.builtin_tasks.values())[: min(limit, len(self.builtin_tasks))]
        scaling = await run_test_time_scaling_study(
            tasks=tasks,
            settings=self.cfg,
            include_neural=False,
        )
        samples = await generate_candidate_dataset(tasks=tasks, settings=self.cfg)
        split = max(2, min(len(tasks) - 1, round(len(tasks) * 0.67)))
        verifier = evaluate_verifier_heldout(
            samples,
            {t.task_id for t in tasks[:split]},
            {t.task_id for t in tasks[split:]},
        )
        memory = PersistentReflexionMemory(self.cfg.db_path)
        mem_report = await run_memory_ablation(tasks=tasks, memory=memory, settings=self.cfg)
        save_research_section(self.cfg.db_path, "scaling", scaling.model_dump(mode="json"))
        save_research_section(self.cfg.db_path, "verifier", verifier.model_dump(mode="json"))
        save_research_section(self.cfg.db_path, "memory", mem_report.model_dump(mode="json"))
        return {
            "reflexion_lessons_count": memory.count(),
            **load_research_summary(self.cfg.db_path),
        }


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

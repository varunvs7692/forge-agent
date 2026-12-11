"""SQLite persistence layer for runs, OpenTelemetry spans, and ablation reports."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from forge_agent.core.models import AblationReport, RunMetrics, SpanRecord


class TelemetryStore:
    """Thread-safe SQLite store for agent execution traces and benchmark results."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    retrieval_mode TEXT NOT NULL,
                    model TEXT NOT NULL,
                    resolved INTEGER NOT NULL,
                    failure_mode TEXT NOT NULL,
                    cost_usd REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS spans (
                    span_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    start_time_ns INTEGER NOT NULL,
                    end_time_ns INTEGER NOT NULL,
                    duration_ms REAL NOT NULL,
                    status TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    failure_mode TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_spans_run ON spans(run_id, start_time_ns);
                CREATE TABLE IF NOT EXISTS ablation_reports (
                    report_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )

    def save_run(self, metrics: RunMetrics) -> None:
        """Persist or update a RunMetrics record."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, task_id, mode, retrieval_mode, model,
                    resolved, failure_mode, cost_usd, latency_ms, created_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    metrics.run_id,
                    metrics.task_id,
                    metrics.mode.value,
                    metrics.retrieval_mode.value,
                    metrics.model,
                    1 if metrics.resolved else 0,
                    metrics.failure_mode.value,
                    metrics.cost_usd,
                    metrics.latency_ms,
                    metrics.created_at.isoformat(),
                    metrics.model_dump_json(),
                ),
            )

    def save_spans(self, spans: list[SpanRecord]) -> None:
        """Persist a batch of SpanRecord items."""
        if not spans:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO spans (
                    span_id, trace_id, run_id, name, stage,
                    start_time_ns, end_time_ns, duration_ms, status,
                    prompt_tokens, completion_tokens, cost_usd, failure_mode, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        s.span_id,
                        s.trace_id,
                        s.run_id,
                        s.name,
                        s.stage,
                        s.start_time_ns,
                        s.end_time_ns,
                        s.duration_ms,
                        s.status,
                        s.prompt_tokens,
                        s.completion_tokens,
                        s.cost_usd,
                        s.failure_mode.value,
                        s.model_dump_json(),
                    )
                    for s in spans
                ],
            )

    def list_runs(self, limit: int = 50) -> list[RunMetrics]:
        """Return most recent agent runs."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [RunMetrics.model_validate_json(r["payload_json"]) for r in rows]

    def get_run(self, run_id: str) -> RunMetrics | None:
        """Return a single RunMetrics by id, if found."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return RunMetrics.model_validate_json(row["payload_json"]) if row else None

    def get_spans(self, run_id: str) -> list[SpanRecord]:
        """Return ordered OpenTelemetry spans for a run."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM spans WHERE run_id = ? ORDER BY start_time_ns ASC",
                (run_id,),
            ).fetchall()
        return [SpanRecord.model_validate_json(r["payload_json"]) for r in rows]

    def save_ablation_report(self, report: AblationReport) -> None:
        """Persist an ablation report."""
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO ablation_reports "
                "(report_id, created_at, payload_json) VALUES (?, ?, ?)",
                (report.report_id, report.created_at.isoformat(), report.model_dump_json()),
            )

    def get_latest_ablation_report(self) -> AblationReport | None:
        """Fetch the most recent ablation benchmark report."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM ablation_reports ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        return AblationReport.model_validate(json.loads(row["payload_json"]))

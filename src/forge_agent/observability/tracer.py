"""OpenTelemetry tracer wrapper recording structured spans to memory, JSONL, and SQLite."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Span, Status, StatusCode

from forge_agent.core.models import FailureMode, SpanRecord, TokenUsage
from forge_agent.observability.store import TelemetryStore


class _CollectingExporter(SpanExporter):
    """In-memory OpenTelemetry SpanExporter capturing finished spans per run."""

    def __init__(self) -> None:
        self.records: list[SpanRecord] = []

    def export(self, spans: Any) -> SpanExportResult:
        for otel_span in spans:
            if not isinstance(otel_span, ReadableSpan):
                continue
            attrs = dict(otel_span.attributes or {})
            start_ns = otel_span.start_time or 0
            end_ns = otel_span.end_time or start_ns
            duration_ms = round(max(0, end_ns - start_ns) / 1_000_000.0, 3)
            ctx = otel_span.get_span_context()
            trace_id_val = ctx.trace_id if ctx is not None else 0
            span_id_val = ctx.span_id if ctx is not None else 0
            parent = otel_span.parent
            raw_failure = str(attrs.get("forge.failure_mode", FailureMode.NONE.value))
            try:
                failure_mode = FailureMode(raw_failure)
            except ValueError:
                failure_mode = FailureMode.NONE

            def _int_attr(attr_map: dict[str, Any], key: str) -> int:
                val = attr_map.get(key, 0)
                return int(val) if isinstance(val, (int, float)) else 0

            def _float_attr(attr_map: dict[str, Any], key: str) -> float:
                val = attr_map.get(key, 0.0)
                return float(val) if isinstance(val, (int, float)) else 0.0

            self.records.append(
                SpanRecord(
                    trace_id=f"{trace_id_val:032x}",
                    span_id=f"{span_id_val:016x}",
                    parent_span_id=f"{parent.span_id:016x}" if parent else None,
                    run_id=str(attrs.get("forge.run_id", "unknown")),
                    name=otel_span.name,
                    stage=str(attrs.get("forge.stage", "agent")),
                    start_time_ns=start_ns,
                    end_time_ns=end_ns,
                    duration_ms=duration_ms,
                    status=otel_span.status.status_code.name,
                    prompt_tokens=_int_attr(attrs, "llm.prompt_tokens"),
                    completion_tokens=_int_attr(attrs, "llm.completion_tokens"),
                    cost_usd=_float_attr(attrs, "llm.cost_usd"),
                    failure_mode=failure_mode,
                    attributes={
                        k: v
                        for k, v in attrs.items()
                        if isinstance(v, (str, int, float, bool))
                    },
                )
            )
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


class TraceHandle:
    """Mutable handle allowing code inside a span context to attach LLM/tool telemetry."""

    def __init__(self, otel_span: Span) -> None:
        self._span = otel_span

    def set_attribute(self, key: str, value: str | int | float | bool) -> None:
        """Attach a scalar attribute to the underlying OpenTelemetry span."""
        self._span.set_attribute(key, value)

    def record_llm(self, model: str, usage: TokenUsage, cost_usd: float) -> None:
        """Attach token and cost attributes for an LLM call."""
        self._span.set_attribute("llm.model", model)
        self._span.set_attribute("llm.prompt_tokens", usage.prompt_tokens)
        self._span.set_attribute("llm.completion_tokens", usage.completion_tokens)
        self._span.set_attribute("llm.cached_tokens", usage.cached_tokens)
        self._span.set_attribute("llm.cost_usd", cost_usd)

    def mark_failure(self, mode: FailureMode, message: str = "") -> None:
        """Mark the span as failed with a taxonomy code."""
        self._span.set_attribute("forge.failure_mode", mode.value)
        if message:
            self._span.set_attribute("forge.error", message[:500])
        self._span.set_status(Status(StatusCode.ERROR, message[:200]))


class RunTracer:
    """Per-run OpenTelemetry tracer emitting live events and persisting span records."""

    def __init__(
        self,
        run_id: str,
        store: TelemetryStore | None = None,
        jsonl_path: Path | None = None,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
        otlp_endpoint: str | None = None,
    ) -> None:
        self.run_id = run_id
        self.store = store
        self.jsonl_path = jsonl_path
        self.event_sink = event_sink
        self._exporter = _CollectingExporter()
        self._provider = TracerProvider()
        self._provider.add_span_processor(SimpleSpanProcessor(self._exporter))
        if otlp_endpoint:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            self._provider.add_span_processor(
                SimpleSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint))
            )
        self._tracer = self._provider.get_tracer("forge_agent")

    @property
    def spans(self) -> list[SpanRecord]:
        """Return all collected SpanRecords so far."""
        return list(self._exporter.records)

    def emit_event(self, event_type: str, data: dict[str, Any]) -> None:
        """Broadcast a structured real-time event for SSE streaming."""
        if self.event_sink is not None:
            self.event_sink(
                {
                    "type": event_type,
                    "run_id": self.run_id,
                    "ts": time.time(),
                    **data,
                }
            )

    @asynccontextmanager
    async def span(
        self,
        name: str,
        stage: str,
        attributes: dict[str, str | int | float | bool] | None = None,
    ) -> AsyncIterator[TraceHandle]:
        """Create an OpenTelemetry span scoped to an agent stage or tool execution."""
        with self._tracer.start_as_current_span(name) as otel_span:
            otel_span.set_attribute("forge.run_id", self.run_id)
            otel_span.set_attribute("forge.stage", stage)
            if attributes:
                for key, val in attributes.items():
                    otel_span.set_attribute(key, val)
            handle = TraceHandle(otel_span)
            self.emit_event("span_start", {"name": name, "stage": stage})
            try:
                yield handle
            except Exception as exc:
                handle.mark_failure(FailureMode.PROVIDER_ERROR, str(exc))
                raise
            finally:
                pass
        if self._exporter.records:
            latest = self._exporter.records[-1]
            self.emit_event(
                "span_end",
                {
                    "name": latest.name,
                    "stage": latest.stage,
                    "duration_ms": latest.duration_ms,
                    "prompt_tokens": latest.prompt_tokens,
                    "completion_tokens": latest.completion_tokens,
                    "cost_usd": latest.cost_usd,
                    "failure_mode": latest.failure_mode.value,
                },
            )

    def flush(self) -> list[SpanRecord]:
        """Flush spans to SQLite and JSONL trace log."""
        self._provider.force_flush()
        records = self.spans
        if self.store is not None and records:
            self.store.save_spans(records)
        if self.jsonl_path is not None and records:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec.model_dump(mode="json")) + "\n")
        return records

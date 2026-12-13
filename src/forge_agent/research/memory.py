"""Persistent SQLite + TF-IDF cross-run Reflexion memory and paired ablation."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from forge_agent.agents.orchestrator import run_benchmark_task
from forge_agent.core.config import ForgeSettings, get_settings
from forge_agent.core.models import AgentMode, BenchmarkTask, FailureMode, RunMetrics
from forge_agent.providers.base import LLMProvider
from forge_agent.providers.factory import build_provider
from forge_agent.providers.replay_provider import ReplayCodingProvider
from forge_agent.sandbox.runner import SandboxBackend, build_sandbox


class ReflexionLesson(BaseModel):
    """Cross-run debugging lesson stored in SQLite memory."""

    lesson_id: str
    task_id: str
    category: str
    issue_summary: str
    failure_mode: str
    lesson_text: str
    resolved_after: bool
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class MemoryAblationReport(BaseModel):
    """Paired evaluation comparing runs with persistent memory off vs on."""

    report_id: str
    dataset_size: int
    lessons_stored: int
    memory_off_pass_rate: float
    memory_on_pass_rate: float
    pass_rate_delta: float
    memory_off_mean_tokens: float
    memory_on_mean_tokens: float
    mean_tokens_delta: float
    mean_retrieved_similarity: float
    retrieved_examples: list[dict[str, Any]] = Field(default_factory=list)


class PersistentReflexionMemory:
    """SQLite-backed episodic Reflexion memory indexed with TF-IDF cosine similarity."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS reflexion_lessons (
                    lesson_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    issue_summary TEXT NOT NULL,
                    failure_mode TEXT NOT NULL,
                    lesson_text TEXT NOT NULL,
                    resolved_after INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_reflexion_task
                    ON reflexion_lessons(task_id);
                """
            )

    def clear(self) -> None:
        """Delete all stored lessons (useful for isolated controlled ablations)."""
        with self._connect() as conn:
            conn.execute("DELETE FROM reflexion_lessons")

    def count(self) -> int:
        """Return total number of stored lessons."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM reflexion_lessons").fetchone()
        return int(row["n"]) if row else 0

    def record_lesson(
        self,
        task_id: str,
        category: str,
        issue_summary: str,
        failure_mode: str,
        lesson_text: str,
        resolved_after: bool,
    ) -> ReflexionLesson:
        """Persist a distilled Reflexion lesson into SQLite."""
        lesson = ReflexionLesson(
            lesson_id=f"les_{uuid.uuid4().hex[:10]}",
            task_id=task_id,
            category=category,
            issue_summary=issue_summary[:400],
            failure_mode=failure_mode,
            lesson_text=lesson_text[:1000],
            resolved_after=resolved_after,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO reflexion_lessons (
                    lesson_id, task_id, category, issue_summary,
                    failure_mode, lesson_text, resolved_after, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lesson.lesson_id,
                    lesson.task_id,
                    lesson.category,
                    lesson.issue_summary,
                    lesson.failure_mode,
                    lesson.lesson_text,
                    1 if lesson.resolved_after else 0,
                    lesson.created_at.isoformat(),
                ),
            )
        return lesson

    def list_lessons(self, limit: int = 200) -> list[ReflexionLesson]:
        """Return recent stored Reflexion lessons."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM reflexion_lessons ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            ReflexionLesson(
                lesson_id=str(r["lesson_id"]),
                task_id=str(r["task_id"]),
                category=str(r["category"]),
                issue_summary=str(r["issue_summary"]),
                failure_mode=str(r["failure_mode"]),
                lesson_text=str(r["lesson_text"]),
                resolved_after=bool(r["resolved_after"]),
                created_at=datetime.fromisoformat(str(r["created_at"])),
            )
            for r in rows
        ]

    def retrieve_similar(
        self,
        query: str,
        top_k: int = 3,
        exclude_task_id: str | None = None,
        min_similarity: float = 0.05,
    ) -> list[tuple[ReflexionLesson, float]]:
        """Retrieve top-k semantically closest lessons using TF-IDF cosine similarity."""
        lessons = self.list_lessons(limit=500)
        if exclude_task_id is not None:
            lessons = [les for les in lessons if les.task_id != exclude_task_id]
        if not lessons:
            return []

        corpus = [
            f"{les.category} {les.issue_summary} {les.failure_mode} {les.lesson_text}"
            for les in lessons
        ]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        matrix = vectorizer.fit_transform(corpus + [query])
        query_vec = matrix[-1]
        doc_vecs = matrix[:-1]
        sims = cosine_similarity(query_vec, doc_vecs).ravel()
        order = np.argsort(-sims)

        hits: list[tuple[ReflexionLesson, float]] = []
        for idx in order[:top_k]:
            score = float(sims[int(idx)])
            if score >= min_similarity:
                hits.append((lessons[int(idx)], round(score, 4)))
        return hits

    @staticmethod
    def format_memory_prompt(hits: list[tuple[ReflexionLesson, float]]) -> str:
        """Render retrieved lessons into an orchestrator prompt suffix."""
        if not hits:
            return ""
        lines = ["[Prior Reflexion Memory Lessons]"]
        for idx, (les, sim) in enumerate(hits, start=1):
            lines.append(
                f"{idx}. (sim={sim:.2f}, category={les.category}, prior={les.task_id}): "
                f"{les.lesson_text}"
            )
        return "\n".join(lines)


def _distill_lesson_from_run(task: BenchmarkTask, metrics: RunMetrics) -> str:
    """Summarize concrete engineering takeaway from an executed run (no gold code copy)."""
    if metrics.resolved:
        files = ", ".join(metrics.files_modified) or "target module"
        return (
            f"Resolved {task.category} bug in {files} in {metrics.steps} steps "
            f"({metrics.repairs} repairs). Verify boundary conditions and run {task.test_command}."
        )
    snippet = (metrics.test_output or metrics.error or "tests failed")[-220:].replace("\n", " ")
    return (
        f"Failure ({metrics.failure_mode.value}) on {task.category}: "
        f"inspect edge cases carefully. Trace excerpt: {snippet}"
    )


async def run_memory_ablation(
    tasks: list[BenchmarkTask],
    memory: PersistentReflexionMemory,
    mode: AgentMode = AgentMode.MULTI_AGENT,
    provider: LLMProvider | None = None,
    sandbox: SandboxBackend | None = None,
    settings: ForgeSettings | None = None,
    clear_before_run: bool = True,
) -> MemoryAblationReport:
    """Measure pass rate & tokens with PersistentReflexionMemory OFF vs ON."""
    cfg = settings or get_settings()
    active_provider = provider or build_provider(cfg)
    active_sandbox = sandbox or build_sandbox(cfg.sandbox_backend, cfg.docker_image)

    if clear_before_run:
        memory.clear()

    # Pass 1: Memory OFF (baseline); collect distilled lessons from resolved/failed runs
    off_results: list[RunMetrics] = []
    for task in tasks:
        metrics, _spans = await run_benchmark_task(
            task=task,
            mode=mode,
            provider=active_provider,
            sandbox=active_sandbox,
            store=None,
            settings=cfg,
        )
        off_results.append(metrics)
        memory.record_lesson(
            task_id=task.task_id,
            category=task.category,
            issue_summary=f"{task.title}. {task.description}",
            failure_mode=metrics.failure_mode.value,
            lesson_text=_distill_lesson_from_run(task, metrics),
            resolved_after=metrics.resolved,
        )

    # Pass 2: Memory ON — retrieve cross-task lessons (exclude exact self-task to avoid leakage)
    on_results: list[RunMetrics] = []
    sims: list[float] = []
    examples: list[dict[str, Any]] = []
    for task in tasks:
        query = f"{task.category} {task.title} {task.description}"
        hits = memory.retrieve_similar(
            query=query,
            top_k=2,
            exclude_task_id=task.task_id,
            min_similarity=0.01,
        )
        top_sim = hits[0][1] if hits else 0.0
        sims.append(top_sim)
        mem_block = memory.format_memory_prompt(hits)
        augmented_task = (
            task.model_copy(
                update={"description": f"{task.description}\n\n{mem_block}"}
            )
            if mem_block
            else task
        )
        metrics, _spans = await run_benchmark_task(
            task=augmented_task,
            mode=mode,
            provider=active_provider,
            sandbox=active_sandbox,
            store=None,
            settings=cfg,
        )
        on_results.append(metrics)
        if len(examples) < 5:
            examples.append(
                {
                    "task_id": task.task_id,
                    "retrieved_from": [h[0].task_id for h in hits],
                    "top_similarity": top_sim,
                    "off_resolved": off_results[len(on_results) - 1].resolved,
                    "on_resolved": metrics.resolved,
                }
            )

    n = max(1, len(tasks))
    off_pass = round(sum(1 for r in off_results if r.resolved) / n, 4)
    on_pass = round(sum(1 for r in on_results if r.resolved) / n, 4)
    off_tok = round(sum(r.usage.total_tokens for r in off_results) / n, 1)
    on_tok = round(sum(r.usage.total_tokens for r in on_results) / n, 1)

    return MemoryAblationReport(
        report_id=f"mem_{uuid.uuid4().hex[:10]}",
        dataset_size=len(tasks),
        lessons_stored=memory.count(),
        memory_off_pass_rate=off_pass,
        memory_on_pass_rate=on_pass,
        pass_rate_delta=round(on_pass - off_pass, 4),
        memory_off_mean_tokens=off_tok,
        memory_on_mean_tokens=on_tok,
        mean_tokens_delta=round(on_tok - off_tok, 1),
        mean_retrieved_similarity=round(sum(sims) / max(1, len(sims)), 4),
        retrieved_examples=examples,
    )


def default_memory_provider_if_unset(settings: ForgeSettings) -> LLMProvider:
    """Helper returning ReplayCodingProvider if caller needs deterministic verification."""
    if settings.provider == "replay":
        return ReplayCodingProvider(model=settings.model)
    return build_provider(settings)


__all__ = [
    "FailureMode",
    "MemoryAblationReport",
    "PersistentReflexionMemory",
    "ReflexionLesson",
    "run_memory_ablation",
]

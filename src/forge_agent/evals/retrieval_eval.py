"""Micro-benchmark measuring code retrieval Recall@1, Recall@3, and MRR across strategies."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from pydantic import BaseModel

from forge_agent.agents.orchestrator import materialize_task_workspace
from forge_agent.core.models import BenchmarkTask, RetrievalMode
from forge_agent.evals.tasks import get_builtin_tasks
from forge_agent.retrieval.hybrid_retriever import HybridCodeRetriever

TARGET_FILES: dict[str, str] = {
    "task_01_pagination": "pkg/paginator.py",
    "task_02_token_bucket": "pkg/limiter.py",
    "task_03_lru_cache": "pkg/cache.py",
    "task_04_hmac_webhook": "pkg/webhook.py",
    "task_05_async_semaphore": "pkg/batch.py",
    "task_06_sql_filter": "pkg/query_builder.py",
    "task_07_retry_policy": "pkg/retry.py",
    "task_08_currency_ledger": "pkg/splitter.py",
    "task_09_dag_topo": "pkg/dag.py",
    "task_10_json_patch": "pkg/config_merge.py",
    "task_11_chunk_splitter": "pkg/chunker.py",
    "task_12_circuit_breaker": "pkg/breaker.py",
}


class RetrievalBenchSummary(BaseModel):
    """Aggregate code retrieval accuracy metrics for one retrieval strategy."""

    mode: RetrievalMode
    tasks: int
    recall_at_1: float
    recall_at_3: float
    mrr: float


def evaluate_code_retrieval(
    tasks: list[BenchmarkTask] | None = None,
) -> list[RetrievalBenchSummary]:
    """Evaluate GREP vs BM25 vs HYBRID_RRF on locating buggy source files."""
    suite = tasks or get_builtin_tasks()
    modes = (RetrievalMode.GREP, RetrievalMode.BM25, RetrievalMode.HYBRID_RRF)
    hits_r1: dict[RetrievalMode, int] = {m: 0 for m in modes}
    hits_r3: dict[RetrievalMode, int] = {m: 0 for m in modes}
    rr_sums: dict[RetrievalMode, float] = {m: 0.0 for m in modes}
    evaluated = 0

    for task in suite:
        expected = TARGET_FILES.get(task.task_id)
        if expected is None:
            continue
        evaluated += 1
        tmp = Path(tempfile.mkdtemp(prefix=f"ret_{task.task_id}_"))
        try:
            materialize_task_workspace(task, tmp)
            retriever = HybridCodeRetriever(tmp)
            query = f"{task.title}\n{task.description}"
            for mode in modes:
                res = retriever.search(
                    query=query, mode=mode, top_k=5, include_tests=False
                )
                paths = [r.path for r in res]
                if paths and paths[0] == expected:
                    hits_r1[mode] += 1
                if expected in paths[:3]:
                    hits_r3[mode] += 1
                if expected in paths:
                    rr_sums[mode] += 1.0 / (paths.index(expected) + 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    denom = max(1, evaluated)
    return [
        RetrievalBenchSummary(
            mode=mode,
            tasks=evaluated,
            recall_at_1=round(hits_r1[mode] / denom, 4),
            recall_at_3=round(hits_r3[mode] / denom, 4),
            mrr=round(rr_sums[mode] / denom, 4),
        )
        for mode in modes
    ]

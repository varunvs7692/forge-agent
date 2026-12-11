"""Tests for Polyglot Tree-sitter RepoMap, Neural Rerank, MCTS, Local HF, and SWE-bench."""

from __future__ import annotations

from pathlib import Path

import pytest

from forge_agent.agents.orchestrator import run_benchmark_task
from forge_agent.core.models import AgentMode, LLMMessage, RetrievalMode
<<<<<<< HEAD
from forge_agent.evals.swebench import evaluate_swebench_localization, fetch_swebench_lite
=======
from forge_agent.evals.swebench import fetch_swebench_lite
>>>>>>> 26d787dbd2b52f2b9caf41eabf878fc3c6eeaf3f
from forge_agent.evals.tasks import get_builtin_tasks
from forge_agent.providers.hf_provider import LocalTransformersProvider
from forge_agent.retrieval.hybrid_retriever import HybridCodeRetriever
from forge_agent.retrieval.treesitter_map import build_polyglot_pagerank_map


def test_polyglot_treesitter_pagerank_and_neural_rerank(tmp_path: Path) -> None:
    (tmp_path / "billing.py").write_text(
        "class InvoiceLedger:\n    def settle_invoice(self, amount: int) -> int:\n"
        "        return amount * 2\n",
        encoding="utf-8",
    )
    (tmp_path / "client.ts").write_text(
        "export interface LedgerClient { id: string; }\n"
        "export function syncLedger(client: LedgerClient) { return settle_invoice(10); }\n",
        encoding="utf-8",
    )
    pmap = build_polyglot_pagerank_map(tmp_path)
    assert set(pmap.languages_detected) >= {"python", "typescript"}
    assert pmap.pagerank_scores.get("billing.py", 0.0) > 0.0
    assert any(u == "client.ts" and v == "billing.py" for u, v, _ in pmap.edges)

    ret = HybridCodeRetriever(tmp_path)
    hits = ret.search("settle invoice ledger amount", mode=RetrievalMode.NEURAL_RERANK, top_k=2)
    assert hits
    assert hits[0].path == "billing.py"


@pytest.mark.asyncio
async def test_mcts_tree_search_and_local_hf_provider() -> None:
    tasks = {t.task_id: t for t in get_builtin_tasks()}
    metrics, spans = await run_benchmark_task(
        task=tasks["task_08_currency_ledger"],
        mode=AgentMode.MCTS_TREE_SEARCH,
    )
    assert metrics.resolved is True
    assert any("mcts" in sp.name for sp in spans)

    hf = LocalTransformersProvider()
    resp = await hf.complete(
        [LLMMessage(role="user", content="Summarize currency bug in 10 words.")],
        max_tokens=20,
    )
    assert resp.usage.completion_tokens > 0


def test_live_swebench_lite_fetch(tmp_path: Path) -> None:
    tasks = fetch_swebench_lite(limit=3, cache_path=tmp_path / "swe.jsonl")
    assert len(tasks) == 3
    assert tasks[0].difficulty == "swebench"
    assert len(tasks[0].description) > 20
<<<<<<< HEAD


def test_real_cloned_swebench_localization() -> None:
    rows = evaluate_swebench_localization(
        repos=("pallets/flask",),
        limit=2,
        modes=(RetrievalMode.BM25, RetrievalMode.HYBRID_RRF),
    )
    assert len(rows) == 2
    assert rows[0].mean_repo_files >= 50
    assert rows[1].recall_at_5 >= 0.5
=======
>>>>>>> 26d787dbd2b52f2b9caf41eabf878fc3c6eeaf3f

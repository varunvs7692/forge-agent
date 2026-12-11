"""Tests for AST repo mapping, code-aware hybrid retrieval, and token budgeting."""

from __future__ import annotations

from pathlib import Path

from forge_agent.core.models import RetrievalMode
from forge_agent.evals.retrieval_eval import evaluate_code_retrieval
from forge_agent.retrieval.ast_map import build_repo_map
from forge_agent.retrieval.budget import ContextItem, pack_context
from forge_agent.retrieval.hybrid_retriever import HybridCodeRetriever, tokenize_code


def test_tokenize_code_splits_camel_and_snake() -> None:
    tokens = tokenize_code("TokenBucket.verifyWebhookSignature_v2")
    assert "token" in tokens
    assert "bucket" in tokens
    assert "verify" in tokens
    assert "webhook" in tokens
    assert "signature" in tokens


def test_ast_repo_map_and_hybrid_retrieval(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg" / "auth.py").write_text(
        "class TokenValidator:\n"
        "    def verify_hmac(self, sig: str) -> bool:\n"
        "        return bool(sig)\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "service.py").write_text(
        "from pkg.auth import TokenValidator\n\n"
        "def handle_webhook(sig: str) -> bool:\n"
        "    return TokenValidator().verify_hmac(sig)\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "billing.py").write_text(
        "def compute_invoice(cents: int) -> int:\n    return cents\n",
        encoding="utf-8",
    )

    repo_map = build_repo_map(tmp_path)
    assert "pkg/auth.py" in repo_map.files
    assert "pkg/service.py" in repo_map.reverse_deps.get("pkg/auth.py", [])
    summary = repo_map.render_summary()
    assert "TokenValidator.verify_hmac" in summary

    retriever = HybridCodeRetriever(tmp_path, repo_map=repo_map)
    for mode in (RetrievalMode.GREP, RetrievalMode.BM25, RetrievalMode.HYBRID_RRF):
        hits = retriever.search("verify hmac signature TokenValidator", mode=mode, top_k=2)
        assert hits
        assert hits[0].path in {"pkg/auth.py", "pkg/service.py"}


def test_pack_context_enforces_token_budget() -> None:
    items = [
        ContextItem(path="a.py", content="x = 1\n" * 40, score=0.9),
        ContextItem(path="b.py", content="y = 2\n" * 400, score=0.7),
        ContextItem(path="c.py", content="z = 3\n" * 400, score=0.5),
    ]
    packed = pack_context(items, max_tokens=280)
    assert packed.estimated_tokens <= 280
    assert "a.py" in packed.included_paths
    assert "c.py" not in packed.included_paths


def test_retrieval_micro_benchmark_runs_cleanly() -> None:
    summaries = evaluate_code_retrieval()
    assert len(summaries) == 3
    hybrid = next(s for s in summaries if s.mode == RetrievalMode.HYBRID_RRF)
    assert hybrid.recall_at_1 >= 0.90
    assert hybrid.mrr >= 0.90

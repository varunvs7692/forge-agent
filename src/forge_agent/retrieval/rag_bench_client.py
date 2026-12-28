"""Optional HTTP client for delegating external knowledge queries to rag-bench."""

from __future__ import annotations

import math
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from forge_agent.core.config import ForgeSettings


class RagBenchHit(BaseModel):
    """Normalized citation hit returned by an external rag-bench gateway."""

    doc_id: str
    chunk_id: str = ""
    heading_path: str = ""
    score: float = 0.0
    excerpt: str = ""
    source: str = "rag_bench"
    matched_symbols: list[str] = Field(default_factory=list)


def _normalize_base_url(raw_url: str) -> str:
    cleaned = raw_url.strip().rstrip("/")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError(f"Invalid RAG_BENCH_URL (contains whitespace/control chars): {raw_url!r}")
    parsed = urlparse(cleaned)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            f"Invalid RAG_BENCH_URL (expected http(s)://host[:port][/path]): {raw_url!r}"
        )
    # Force port parsing now so malformed ports like http://host:abc fail fast.
    _ = parsed.port
    return cleaned


class RagBenchClient:
    """Async client for optional rag-bench (`:8001`) knowledge retrieval."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        timeout_sec: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not math.isfinite(timeout_sec) or timeout_sec <= 0:
            raise ValueError(f"timeout_sec must be positive and finite, got {timeout_sec!r}")
        self.base_url = _normalize_base_url(base_url)
        self.api_key = api_key.strip() if api_key and api_key.strip() else None
        self.timeout_sec = timeout_sec
        self._transport = transport

    @classmethod
    def from_settings(cls, settings: ForgeSettings) -> RagBenchClient | None:
        """Build a client when `rag_bench_url` is configured, else return None."""
        raw = settings.rag_bench_url
        if not raw or not raw.strip():
            return None
        return cls(
            base_url=raw,
            api_key=settings.rag_bench_api_key,
            timeout_sec=settings.rag_bench_timeout_sec,
        )

    async def query(
        self,
        query: str,
        top_k: int = 5,
        strategy: str = "hybrid_rrf_rerank",
        use_cache: bool = True,
    ) -> list[RagBenchHit]:
        """Query rag-bench `POST /api/query` and return normalized citation hits."""
        cleaned_query = query.strip()
        if len(cleaned_query) < 2:
            return []

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "query": cleaned_query,
            "strategy": strategy,
            "top_k": max(1, min(12, top_k)),
            "use_cache": use_cache,
            "use_local_llm": False,
        }

        async with httpx.AsyncClient(
            timeout=self.timeout_sec,
            transport=self._transport,
            follow_redirects=False,
        ) as client:
            resp = await client.post(
                f"{self.base_url}/api/query",
                json=payload,
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()

        if not isinstance(data, dict):
            raise ValueError("Unexpected rag-bench response: expected JSON object.")
        citations = data.get("citations", [])
        if not isinstance(citations, list):
            raise ValueError("Unexpected rag-bench response: 'citations' must be a list.")

        hits: list[RagBenchHit] = []
        for item in citations:
            if not isinstance(item, dict):
                continue
            doc_id = str(item.get("doc_id", "")).strip()
            if not doc_id:
                continue
            heading = str(item.get("heading_path", "")).strip()
            raw_score = item.get("score", 0.0)
            if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
                score = 0.0
            else:
                score = float(raw_score) if math.isfinite(raw_score) else 0.0
            hits.append(
                RagBenchHit(
                    doc_id=doc_id,
                    chunk_id=str(item.get("chunk_id", "")),
                    heading_path=heading,
                    score=score,
                    excerpt=str(item.get("excerpt", "")),
                    matched_symbols=[heading] if heading else [],
                )
            )
        return hits

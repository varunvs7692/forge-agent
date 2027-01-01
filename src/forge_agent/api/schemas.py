"""Request schemas and workspace-path confinement helpers for Forge Agent API."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal

from fastapi import HTTPException
from pydantic import BaseModel, Field, StringConstraints

from forge_agent.core.models import AgentMode, RetrievalMode
from forge_agent.sandbox.guardrails import SENSITIVE_PATH_PATTERNS

_EXTRA_BLOCKED_SEGMENTS = (".ssh", ".aws", ".gnupg", "/etc/", "/root/")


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


__all__ = [
    "AblationRunRequest",
    "ApprovalDecisionPayload",
    "RagQueryPayload",
    "StartRunRequest",
    "_resolve_confined_dir",
]

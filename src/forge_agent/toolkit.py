"""Shared developer-tool helpers for codebase localization, static audit, and MCP config."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from forge_agent.core.models import RetrievalMode
from forge_agent.retrieval.ast_map import IGNORED_DIRS, iter_repo_files
from forge_agent.retrieval.hybrid_retriever import HybridCodeRetriever
from forge_agent.retrieval.treesitter_map import build_polyglot_pagerank_map
from forge_agent.sandbox.ast_critic import (
    detect_ast_antipattern_lines,
    max_function_complexity_info,
)
from forge_agent.sandbox.guardrails import (
    SUSPICIOUS_CODE_PATTERNS,
    find_suspicious_code_pattern_lines,
)

_TEXT_CODE_SUFFIXES = {".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java"}
_CRITICAL_PATTERNS = {"shell_injection_risk", "dynamic_exec", "os_system", "hardcoded_secret"}


class FileAuditFinding(BaseModel):
    """Security, complexity, or AST anti-pattern finding detected in a repository file."""

    path: str
    severity: str
    rule: str
    detail: str
    line: int | None = Field(default=None, ge=1)


class WorkspaceAuditReport(BaseModel):
    """Static code-health, PageRank hotspot, and security scorecard for any repository."""

    workspace: str
    files_scanned: int
    languages_detected: list[str]
    cross_file_edges: int
    high_risk_count: int
    warning_count: int
    top_hotspots: list[dict[str, float | str]] = Field(default_factory=list)
    findings: list[FileAuditFinding] = Field(default_factory=list)


def locate_relevant_files(
    workspace: Path,
    query: str,
    mode: RetrievalMode = RetrievalMode.HYBRID_RRF,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Rank repository files matching a bug report or feature query."""
    ws = workspace.resolve()
    retriever = HybridCodeRetriever(ws)
    bounded_k = max(1, min(20, top_k))
    hits = retriever.search(query=query, mode=mode, top_k=bounded_k)
    return [
        {
            "path": h.path,
            "score": round(h.score, 4),
            "bm25_score": round(h.bm25_score, 4),
            "dense_score": round(h.dense_score, 4),
            "ast_bonus": round(h.ast_bonus, 4),
            "matched_symbols": h.matched_symbols,
        }
        for h in hits
    ]


def _should_skip_audit_path(rel_parts: tuple[str, ...], include_tests: bool) -> bool:
    if any(part in IGNORED_DIRS or part.startswith(".") for part in rel_parts):
        return True
    if not include_tests:
        lower_parts = [p.lower() for p in rel_parts]
        if any(p in {"tests", "test", "fixtures"} for p in lower_parts[:-1]):
            return True
        filename = lower_parts[-1]
        if filename.startswith("test_") or filename.endswith("_test.py"):
            return True
    return False


def audit_workspace(
    workspace: Path,
    max_files: int = 80,
    include_tests: bool = False,
    complexity_threshold: int = 18,
) -> WorkspaceAuditReport:
    """Audit repository files for secret/injection patterns, complexity spikes, and hotspots."""
    ws = workspace.resolve()
    pmap = build_polyglot_pagerank_map(ws)
    ranked = sorted(pmap.pagerank_scores.items(), key=lambda kv: -kv[1])[:8]
    hotspots: list[dict[str, float | str]] = [
        {"path": path, "pagerank": round(score, 5)} for path, score in ranked
    ]

    candidate_files: list[Path] = []
    for path in iter_repo_files(ws, _TEXT_CODE_SUFFIXES):
        rel = path.relative_to(ws)
        if _should_skip_audit_path(rel.parts, include_tests=include_tests):
            continue
        candidate_files.append(path)
        if len(candidate_files) >= max_files:
            break

    findings: list[FileAuditFinding] = []
    for path in candidate_files:
        rel_str = path.relative_to(ws).as_posix()
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        is_py = path.suffix.lower() == ".py"
        matched_lines = find_suspicious_code_pattern_lines(text, is_python=is_py)
        for label, _ in SUSPICIOUS_CODE_PATTERNS:
            if label in matched_lines and label in _CRITICAL_PATTERNS:
                findings.append(
                    FileAuditFinding(
                        path=rel_str,
                        severity="high",
                        rule=label,
                        detail=f"Matched suspicious security pattern '{label}'",
                        line=matched_lines[label],
                    )
                )

        if is_py:
            issue_lines = detect_ast_antipattern_lines(text)
            for issue in sorted(issue_lines):
                findings.append(
                    FileAuditFinding(
                        path=rel_str,
                        severity="warn",
                        rule=issue,
                        detail=f"AST anti-pattern detected: {issue}",
                        line=issue_lines[issue],
                    )
                )
            fn_name, cc, fn_line = max_function_complexity_info(text)
            if cc >= complexity_threshold:
                findings.append(
                    FileAuditFinding(
                        path=rel_str,
                        severity="warn",
                        rule="high_cyclomatic_complexity",
                        detail=(
                            f"Function `{fn_name}` McCabe complexity {cc} >= {complexity_threshold}"
                        ),
                        line=fn_line,
                    )
                )

    high_risk = sum(1 for f in findings if f.severity == "high")
    warnings = sum(1 for f in findings if f.severity != "high")
    return WorkspaceAuditReport(
        workspace=str(ws),
        files_scanned=len(candidate_files),
        languages_detected=pmap.languages_detected,
        cross_file_edges=len(pmap.edges),
        high_risk_count=high_risk,
        warning_count=warnings,
        top_hotspots=hotspots,
        findings=findings,
    )


def generate_mcp_client_config(client: str = "all", runner: str = "uvx") -> dict[str, Any]:
    """Build copy-paste MCP client configuration snippets for popular AI IDEs."""
    runner_key = runner.lower()
    if runner_key == "forge":
        server_entry: dict[str, Any] = {"command": "forge", "args": ["mcp"]}
    elif runner_key == "python":
        server_entry = {"command": sys.executable, "args": ["-m", "forge_agent", "mcp"]}
    else:
        server_entry = {
            "command": "uvx",
            "args": ["--from", "git+https://github.com/varunvs7692/forge-agent", "forge", "mcp"],
        }

    configs: dict[str, Any] = {
        "claude_desktop": {"mcpServers": {"forge-agent": server_entry}},
        "cursor": {"mcpServers": {"forge-agent": server_entry}},
        "antigravity": {"mcpServers": {"forge-agent": server_entry}},
        "vscode": {"servers": {"forge-agent": {"type": "stdio", **server_entry}}},
    }
    aliases = {"claude": "claude_desktop"}
    normalized = aliases.get(client.lower(), client.lower())
    if normalized == "all":
        return configs
    if normalized in configs:
        return {normalized: configs[normalized]}
    raise ValueError(
        f"Unsupported client {client!r}. Choose: all, claude, cursor, vscode, antigravity"
    )

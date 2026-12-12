"""Model Context Protocol (MCP) server exposing Forge Agent AST, retrieval, and sandbox tools."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from forge_agent import __version__
from forge_agent.core.models import RetrievalMode
from forge_agent.retrieval.ast_map import IGNORED_DIRS, build_repo_map
from forge_agent.retrieval.call_graph import CallGraph
from forge_agent.retrieval.treesitter_map import build_polyglot_pagerank_map
from forge_agent.sandbox.guardrails import (
    GuardrailViolation,
    inspect_patch_safety,
    resolve_safe_path,
)
from forge_agent.sandbox.runner import LocalWorktreeSandbox
from forge_agent.toolkit import audit_workspace, locate_relevant_files


def build_mcp_server() -> FastMCP:
    """Create a FastMCP server exposing Forge Agent's code intelligence and sandbox tools."""
    mcp = FastMCP(
        f"forge-agent v{__version__}",
        instructions=(
            "Polyglot Tree-sitter + PageRank RepoMap, hybrid BM25/neural search, static "
            "code/secret audit, and non-destructive patch verification tools."
        ),
    )

    @mcp.tool()
    def forge_repo_map(workspace_path: str, max_files: int = 25) -> str:
        """Return an AST symbol and reverse-dependency summary of a Python repository."""
        ws = Path(workspace_path).resolve()
        if not ws.exists() or not ws.is_dir():
            return json.dumps({"error": f"Workspace not found: {workspace_path}"})
        repo_map = build_repo_map(ws)
        return repo_map.render_summary(max_files=max_files)

    @mcp.tool()
    def forge_impact_analysis(
        workspace_path: str,
        symbol_name: str,
        max_hops: int = 2,
    ) -> str:
        """Analyze direct and transitive callers of a symbol across files using AST CallGraph."""
        ws = Path(workspace_path).resolve()
        if not ws.exists() or not ws.is_dir():
            return json.dumps({"error": f"Workspace not found: {workspace_path}"})
        graph = CallGraph.from_workspace(ws)
        report = graph.impact_radius(symbol_name=symbol_name, max_hops=max_hops)
        return report.model_dump_json(indent=2)

    @mcp.tool()
    def forge_hybrid_search(
        workspace_path: str,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid_rrf",
    ) -> str:
        """Search a repository using GREP, BM25, or Hybrid RRF + AST dependency scoring."""
        ws = Path(workspace_path).resolve()
        if not ws.exists() or not ws.is_dir():
            return json.dumps({"error": f"Workspace not found: {workspace_path}"})
        try:
            ret_mode = RetrievalMode(mode)
        except ValueError:
            ret_mode = RetrievalMode.HYBRID_RRF
        hits = locate_relevant_files(workspace=ws, query=query, mode=ret_mode, top_k=top_k)
        return json.dumps(hits, indent=2)

    @mcp.tool()
    def forge_polyglot_map(workspace_path: str, top_k: int = 15) -> str:
        """Build a polyglot Tree-sitter (Python/JS/TS/TSX) + NetworkX PageRank RepoMap."""
        ws = Path(workspace_path).resolve()
        if not ws.exists() or not ws.is_dir():
            return json.dumps({"error": f"Workspace not found: {workspace_path}"})
        pmap = build_polyglot_pagerank_map(ws)
        ranked = sorted(pmap.pagerank_scores.items(), key=lambda kv: -kv[1])[: max(1, top_k)]
        return json.dumps(
            {
                "languages": pmap.languages_detected,
                "files_indexed": len(pmap.symbols_by_file),
                "cross_file_edges": len(pmap.edges),
                "top_files": [
                    {
                        "path": path,
                        "pagerank": round(score, 6),
                        "symbols": len(pmap.symbols_by_file.get(path, [])),
                    }
                    for path, score in ranked
                ],
            },
            indent=2,
        )

    @mcp.tool()
    def forge_code_audit(
        workspace_path: str,
        max_files: int = 80,
        include_tests: bool = False,
    ) -> str:
        """Audit a repo for hardcoded secrets, shell risks, AST complexity, and hotspots."""
        ws = Path(workspace_path).resolve()
        if not ws.exists() or not ws.is_dir():
            return json.dumps({"error": f"Workspace not found: {workspace_path}"})
        report = audit_workspace(ws, max_files=max_files, include_tests=include_tests)
        return report.model_dump_json(indent=2)

    @mcp.tool()
    def forge_safe_read(
        workspace_path: str,
        rel_path: str,
        start_line: int = 1,
        end_line: int = 120,
    ) -> str:
        """Read a line range from a workspace file with traversal and secret guardrails."""
        ws = Path(workspace_path).resolve()
        try:
            target = resolve_safe_path(ws, rel_path)
        except GuardrailViolation as exc:
            return json.dumps({"blocked": True, "reason": str(exc)})
        if not target.exists() or not target.is_file():
            return json.dumps({"error": f"File not found: {rel_path}"})
        lines = target.read_text(encoding="utf-8").splitlines()
        s = max(1, start_line)
        e = min(len(lines), max(s, end_line))
        numbered = [f"{i}: {lines[i - 1]}" for i in range(s, e + 1)]
        return "\n".join(numbered)

    @mcp.tool()
    async def forge_verify_patch(
        workspace_path: str,
        rel_path: str,
        search: str,
        replace: str,
        test_command: str = "pytest -q",
    ) -> str:
        """Safely verify a candidate patch inside an isolated temp copy without mutating source."""
        ws = Path(workspace_path).resolve()
        try:
            target = resolve_safe_path(ws, rel_path)
        except GuardrailViolation as exc:
            return json.dumps({"verified": False, "blocked": True, "reason": str(exc)})
        if not target.exists():
            return json.dumps({"verified": False, "reason": f"File not found: {rel_path}"})

        old_content = target.read_text(encoding="utf-8")
        if search not in old_content:
            return json.dumps({"verified": False, "reason": "Search block not found in file."})
        new_content = old_content.replace(search, replace, 1)

        assessment = inspect_patch_safety(rel_path, old_content, new_content)
        if assessment.blocked or not assessment.syntax_valid:
            return json.dumps(
                {
                    "verified": False,
                    "blocked": assessment.blocked,
                    "syntax_valid": assessment.syntax_valid,
                    "reason": assessment.block_reason or assessment.syntax_error,
                }
            )

        tmp = Path(tempfile.mkdtemp(prefix="forge_mcp_verify_"))
        try:
            shutil.copytree(
                ws,
                tmp / "repo",
                ignore=shutil.ignore_patterns(*IGNORED_DIRS),
            )
            repo_copy = tmp / "repo"
            copy_target = resolve_safe_path(repo_copy, rel_path)
            copy_target.write_text(new_content, encoding="utf-8")

            sandbox = LocalWorktreeSandbox()
            res = await sandbox.run_command(repo_copy, test_command, timeout_sec=30)
            return json.dumps(
                {
                    "verified": res.exit_code == 0 and not res.timed_out,
                    "exit_code": res.exit_code,
                    "lines_changed": assessment.lines_changed,
                    "risk_score": assessment.risk_score,
                    "diff": assessment.unified_diff,
                    "test_output": res.combined_output,
                },
                indent=2,
            )
        except GuardrailViolation as exc:
            return json.dumps({"verified": False, "blocked": True, "reason": str(exc)})
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    return mcp


def main() -> None:
    """Run Forge Agent MCP server over stdio."""
    server = build_mcp_server()
    server.run(transport="stdio")

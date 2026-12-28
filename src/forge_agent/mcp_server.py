"""Model Context Protocol (MCP) server exposing Forge Agent AST, retrieval, and sandbox tools."""

from __future__ import annotations

import json
import os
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
    validate_command,
)
from forge_agent.sandbox.runner import LocalWorktreeSandbox
from forge_agent.toolkit import audit_workspace, locate_relevant_files


def _resolve_mcp_workspace(workspace_path: str) -> Path:
    """Resolve and validate an MCP workspace path, enforcing optional root confinement."""
    if not isinstance(workspace_path, str) or not workspace_path.strip():
        raise GuardrailViolation("Empty workspace path is not permitted.")
    if "\x00" in workspace_path:
        raise GuardrailViolation("Invalid workspace path: contains NUL byte.")

    raw_root = (
        os.environ.get("FORGE_MCP_ROOT") or os.environ.get("FORGE_WORKSPACE_ROOT") or ""
    ).strip()
    root: Path | None = None
    if raw_root:
        if "\x00" in raw_root:
            raise GuardrailViolation("Invalid MCP root configuration.")
        try:
            root = Path(raw_root).expanduser().resolve()
        except (OSError, ValueError) as exc:
            raise GuardrailViolation(f"Invalid MCP root configuration: {exc}") from exc

    try:
        candidate = Path(workspace_path.strip()).expanduser()
        ws = (
            candidate.resolve()
            if candidate.is_absolute() or root is None
            else (root / candidate).resolve()
        )
    except (OSError, ValueError) as exc:
        raise GuardrailViolation(f"Invalid workspace path: {exc}") from exc

    if root is not None:
        try:
            ws.relative_to(root)
        except ValueError as exc:
            raise GuardrailViolation(
                f"Workspace path escapes configured MCP root: {workspace_path}"
            ) from exc

    if not ws.exists() or not ws.is_dir():
        raise FileNotFoundError(f"Workspace not found: {workspace_path}")
    return ws


def _check_workspace_symlinks(ws: Path) -> None:
    """Reject symlinks inside non-ignored workspace paths that escape `ws`."""
    root = ws.resolve()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        kept_dirs: list[str] = []
        for dirname in dirnames:
            if dirname in IGNORED_DIRS:
                continue
            entry = base / dirname
            if entry.is_symlink():
                target = entry.resolve(strict=False)
                try:
                    target.relative_to(root)
                except ValueError as exc:
                    rel = entry.relative_to(root).as_posix()
                    raise GuardrailViolation(
                        f"Symlink escapes workspace root: {rel}"
                    ) from exc
            else:
                kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in filenames:
            entry = base / filename
            if entry.is_symlink():
                target = entry.resolve(strict=False)
                try:
                    target.relative_to(root)
                except ValueError as exc:
                    rel = entry.relative_to(root).as_posix()
                    raise GuardrailViolation(
                        f"Symlink escapes workspace root: {rel}"
                    ) from exc


def _resolve_workspace_or_error(workspace_path: str) -> tuple[Path | None, str | None]:
    """Return `(resolved_path, None)` or `(None, json_error_payload)`."""
    try:
        return _resolve_mcp_workspace(workspace_path), None
    except GuardrailViolation as exc:
        return None, json.dumps({"blocked": True, "reason": str(exc)})
    except FileNotFoundError as exc:
        return None, json.dumps({"error": str(exc)})


def _run_repo_map(workspace_path: str, max_files: int) -> str:
    ws, err = _resolve_workspace_or_error(workspace_path)
    if err is not None or ws is None:
        return err or json.dumps({"error": "Invalid workspace."})
    return build_repo_map(ws).render_summary(max_files=max_files)


def _run_impact_analysis(workspace_path: str, symbol_name: str, max_hops: int) -> str:
    ws, err = _resolve_workspace_or_error(workspace_path)
    if err is not None or ws is None:
        return err or json.dumps({"error": "Invalid workspace."})
    graph = CallGraph.from_workspace(ws)
    return graph.impact_radius(symbol_name=symbol_name, max_hops=max_hops).model_dump_json(
        indent=2
    )


def _run_hybrid_search(workspace_path: str, query: str, top_k: int, mode: str) -> str:
    ws, err = _resolve_workspace_or_error(workspace_path)
    if err is not None or ws is None:
        return err or json.dumps({"error": "Invalid workspace."})
    try:
        ret_mode = RetrievalMode(mode)
    except ValueError:
        ret_mode = RetrievalMode.HYBRID_RRF
    hits = locate_relevant_files(workspace=ws, query=query, mode=ret_mode, top_k=top_k)
    return json.dumps(hits, indent=2)


def _run_polyglot_map(workspace_path: str, top_k: int) -> str:
    ws, err = _resolve_workspace_or_error(workspace_path)
    if err is not None or ws is None:
        return err or json.dumps({"error": "Invalid workspace."})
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


def _run_code_audit(workspace_path: str, max_files: int, include_tests: bool) -> str:
    ws, err = _resolve_workspace_or_error(workspace_path)
    if err is not None or ws is None:
        return err or json.dumps({"error": "Invalid workspace."})
    return audit_workspace(ws, max_files=max_files, include_tests=include_tests).model_dump_json(
        indent=2
    )


def _run_safe_read(workspace_path: str, rel_path: str, start_line: int, end_line: int) -> str:
    try:
        ws = _resolve_mcp_workspace(workspace_path)
        target = resolve_safe_path(ws, rel_path)
    except GuardrailViolation as exc:
        return json.dumps({"blocked": True, "reason": str(exc)})
    except FileNotFoundError as exc:
        return json.dumps({"error": str(exc)})
    if not target.exists() or not target.is_file():
        return json.dumps({"error": f"File not found: {rel_path}"})
    lines = target.read_text(encoding="utf-8").splitlines()
    s = max(1, start_line)
    e = min(len(lines), max(s, end_line))
    return "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))


async def _execute_patch_in_copy(
    ws: Path,
    rel_path: str,
    new_content: str,
    test_command: str,
    lines_changed: int,
    risk_score: float,
    diff: str,
) -> str:
    tmp = Path(tempfile.mkdtemp(prefix="forge_mcp_verify_"))
    try:
        shutil.copytree(
            ws,
            tmp / "repo",
            ignore=shutil.ignore_patterns(*IGNORED_DIRS),
            ignore_dangling_symlinks=True,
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
                "lines_changed": lines_changed,
                "risk_score": risk_score,
                "diff": diff,
                "test_output": res.combined_output,
            },
            indent=2,
        )
    except GuardrailViolation as exc:
        return json.dumps({"verified": False, "blocked": True, "reason": str(exc)})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


async def _run_verify_patch(
    workspace_path: str,
    rel_path: str,
    search: str,
    replace: str,
    test_command: str,
) -> str:
    try:
        ws = _resolve_mcp_workspace(workspace_path)
        target = resolve_safe_path(ws, rel_path)
        validate_command(test_command)
    except GuardrailViolation as exc:
        return json.dumps({"verified": False, "blocked": True, "reason": str(exc)})
    except FileNotFoundError as exc:
        return json.dumps({"verified": False, "reason": str(exc)})
    if not target.exists() or not target.is_file():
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

    try:
        _check_workspace_symlinks(ws)
    except GuardrailViolation as exc:
        return json.dumps({"verified": False, "blocked": True, "reason": str(exc)})

    return await _execute_patch_in_copy(
        ws=ws,
        rel_path=rel_path,
        new_content=new_content,
        test_command=test_command,
        lines_changed=assessment.lines_changed,
        risk_score=assessment.risk_score,
        diff=assessment.unified_diff,
    )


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
        return _run_repo_map(workspace_path, max_files)

    @mcp.tool()
    def forge_impact_analysis(
        workspace_path: str,
        symbol_name: str,
        max_hops: int = 2,
    ) -> str:
        """Analyze direct and transitive callers of a symbol across files using AST CallGraph."""
        return _run_impact_analysis(workspace_path, symbol_name, max_hops)

    @mcp.tool()
    def forge_hybrid_search(
        workspace_path: str,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid_rrf",
    ) -> str:
        """Search a repository using GREP, BM25, or Hybrid RRF + AST dependency scoring."""
        return _run_hybrid_search(workspace_path, query, top_k, mode)

    @mcp.tool()
    def forge_polyglot_map(workspace_path: str, top_k: int = 15) -> str:
        """Build a polyglot Tree-sitter (Python/JS/TS/TSX) + NetworkX PageRank RepoMap."""
        return _run_polyglot_map(workspace_path, top_k)

    @mcp.tool()
    def forge_code_audit(
        workspace_path: str,
        max_files: int = 80,
        include_tests: bool = False,
    ) -> str:
        """Audit a repo for hardcoded secrets, shell risks, AST complexity, and hotspots."""
        return _run_code_audit(workspace_path, max_files, include_tests)

    @mcp.tool()
    def forge_safe_read(
        workspace_path: str,
        rel_path: str,
        start_line: int = 1,
        end_line: int = 120,
    ) -> str:
        """Read a line range from a workspace file with traversal and secret guardrails."""
        return _run_safe_read(workspace_path, rel_path, start_line, end_line)

    @mcp.tool()
    async def forge_verify_patch(
        workspace_path: str,
        rel_path: str,
        search: str,
        replace: str,
        test_command: str = "pytest -q",
    ) -> str:
        """Safely verify a candidate patch inside an isolated temp copy without mutating source."""
        return await _run_verify_patch(workspace_path, rel_path, search, replace, test_command)

    return mcp


def main() -> None:
    """Run Forge Agent MCP server over stdio."""
    server = build_mcp_server()
    server.run(transport="stdio")

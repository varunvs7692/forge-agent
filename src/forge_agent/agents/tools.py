"""Sandboxed agent tool implementations with guardrails, HITL gates, and telemetry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from forge_agent.core.models import FailureMode, RetrievalMode, ToolCall, ToolResult
from forge_agent.observability.tracer import RunTracer
from forge_agent.retrieval.ast_map import IGNORED_DIRS
from forge_agent.retrieval.hybrid_retriever import HybridCodeRetriever
from forge_agent.retrieval.rag_bench_client import RagBenchClient
from forge_agent.sandbox.guardrails import (
    GuardrailViolation,
    compute_unified_diff,
    inspect_patch_safety,
    resolve_safe_path,
)
from forge_agent.sandbox.hitl import ApprovalBroker
from forge_agent.sandbox.runner import SandboxBackend, SandboxUnavailableError

OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List source files in the repository workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subdir": {"type": "string", "default": "."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search repository code for symbols, error strings, or concepts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "default": 4},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file_range",
            "description": "Read a line range from a file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 120},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": "Modify a source file using exact search-and-replace or full content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "search": {"type": "string", "default": ""},
                    "replace": {"type": "string", "default": ""},
                    "full_content": {"type": "string"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run an allowlisted verification command inside the sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "default": "pytest -q"},
                },
            },
        },
    },
]


class ToolRegistry:
    """Executes tool calls against a workspace with guardrails, HITL, and OTel spans."""

    def __init__(
        self,
        run_id: str,
        workspace: Path,
        retriever: HybridCodeRetriever,
        retrieval_mode: RetrievalMode,
        sandbox: SandboxBackend,
        approval_broker: ApprovalBroker,
        tracer: RunTracer,
        timeout_sec: int = 30,
        allow_test_edits: bool = False,
        rag_bench_client: RagBenchClient | None = None,
    ) -> None:
        self.run_id = run_id
        self.workspace = workspace.resolve()
        self.retriever = retriever
        self.retrieval_mode = retrieval_mode
        self.sandbox = sandbox
        self.approval_broker = approval_broker
        self.tracer = tracer
        self.timeout_sec = timeout_sec
        self.allow_test_edits = allow_test_edits
        self.rag_bench_client = rag_bench_client
        self.original_snapshots: dict[str, str] = {}
        self.modified_files: set[str] = set()
        self.last_test_output: str = ""

    def refresh_retriever(self) -> None:
        """Rebuild retrieval index after file edits."""
        self.retriever = HybridCodeRetriever(self.workspace)

    def build_cumulative_diff(self) -> str:
        """Compute unified diff of all modified files relative to their initial snapshots."""
        diffs: list[str] = []
        for rel_path in sorted(self.modified_files):
            target = self.workspace / rel_path
            old_text = self.original_snapshots.get(rel_path, "")
            new_text = target.read_text(encoding="utf-8") if target.exists() else ""
            diff = compute_unified_diff(rel_path, old_text, new_text)
            if diff:
                diffs.append(diff)
        return "\n".join(diffs)

    async def execute(self, call: ToolCall) -> ToolResult:
        """Dispatch a tool call inside a traced span."""
        async with self.tracer.span(
            f"tool.{call.name}",
            stage="tool",
            attributes={"tool.name": call.name},
        ) as span:
            try:
                if call.name == "list_files":
                    result = self._list_files(call)
                elif call.name == "search_code":
                    result = await self._search_code(call)
                elif call.name == "read_file_range":
                    result = self._read_file_range(call)
                elif call.name == "apply_patch":
                    result = await self._apply_patch(call)
                elif call.name == "run_tests":
                    result = await self._run_tests(call)
                else:
                    result = ToolResult(
                        tool_call_id=call.id,
                        name=call.name,
                        success=False,
                        output=f"Unknown tool: {call.name}",
                        failure_mode=FailureMode.TOOL_MISUSE,
                    )
            except GuardrailViolation as exc:
                result = ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    success=False,
                    output=f"Guardrail blocked action: {exc}",
                    failure_mode=FailureMode.GUARDRAIL_BLOCKED,
                )
            except SandboxUnavailableError as exc:
                result = ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    success=False,
                    output=f"Sandbox unavailable: {exc}",
                    failure_mode=FailureMode.PROVIDER_ERROR,
                )
            except Exception as exc:
                result = ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    success=False,
                    output=f"Tool error ({type(exc).__name__}): {exc}",
                    failure_mode=FailureMode.TOOL_MISUSE,
                )

            if not result.success and result.failure_mode != FailureMode.NONE:
                span.mark_failure(result.failure_mode, result.output[:300])
            span.set_attribute("tool.success", result.success)
            return result

    def _list_files(self, call: ToolCall) -> ToolResult:
        subdir = str(call.arguments.get("subdir", "."))
        base = resolve_safe_path(self.workspace, subdir) if subdir != "." else self.workspace
        if not base.exists() or not base.is_dir():
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                success=False,
                output=f"Directory not found: {subdir}",
                failure_mode=FailureMode.TOOL_MISUSE,
            )
        paths = [
            p.relative_to(self.workspace).as_posix()
            for p in sorted(base.rglob("*"))
            if p.is_file() and not any(part in IGNORED_DIRS for part in p.parts)
        ]
        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            success=True,
            output="\n".join(paths) if paths else "(empty directory)",
        )

    async def _search_code(self, call: ToolCall) -> ToolResult:
        query = str(call.arguments.get("query", "")).strip()
        if not query:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                success=False,
                output="Missing non-empty 'query' argument.",
                failure_mode=FailureMode.TOOL_MISUSE,
            )
        top_k = max(1, min(10, int(call.arguments.get("top_k", 4))))
        hits = self.retriever.search(query=query, mode=self.retrieval_mode, top_k=top_k)
        payload = [
            {
                "path": h.path,
                "score": h.score,
                "matched_symbols": h.matched_symbols,
                "preview": "\n".join(h.content.splitlines()[:30]),
            }
            for h in hits
        ]
        metadata: dict[str, Any] = {"paths": [h.path for h in hits]}
        output_obj: Any = payload

        if self.rag_bench_client is not None:
            try:
                ext_hits = await self.rag_bench_client.query(query=query, top_k=top_k)
            except (httpx.HTTPError, ValueError):
                metadata["rag_bench_status"] = "unavailable"
            else:
                if ext_hits:
                    ext_payload = [
                        {
                            "source": h.source,
                            "doc_id": h.doc_id,
                            "chunk_id": h.chunk_id,
                            "heading_path": h.heading_path,
                            "score": h.score,
                            "excerpt": h.excerpt,
                        }
                        for h in ext_hits
                    ]
                    metadata["rag_bench_status"] = "ok"
                    metadata["external_docs"] = ext_payload
                    output_obj = {"results": payload, "external_docs": ext_payload}
                else:
                    metadata["rag_bench_status"] = "empty"

        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            success=True,
            output=json.dumps(output_obj, indent=2),
            metadata=metadata,
        )

    def _read_file_range(self, call: ToolCall) -> ToolResult:
        rel_path = str(call.arguments.get("path", ""))
        target = resolve_safe_path(self.workspace, rel_path)
        if not target.exists() or not target.is_file():
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                success=False,
                output=f"File does not exist: {rel_path}",
                failure_mode=FailureMode.CONTEXT_MISS,
            )
        lines = target.read_text(encoding="utf-8").splitlines()
        start_line = max(1, int(call.arguments.get("start_line", 1)))
        end_line = min(len(lines), max(start_line, int(call.arguments.get("end_line", 120))))
        numbered = [
            f"{idx}: {lines[idx - 1]}" for idx in range(start_line, end_line + 1)
        ]
        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            success=True,
            output=f"# {rel_path} (lines {start_line}-{end_line} of {len(lines)})\n"
            + "\n".join(numbered),
        )

    async def _apply_patch(self, call: ToolCall) -> ToolResult:
        rel_path = str(call.arguments.get("path", ""))
        target = resolve_safe_path(self.workspace, rel_path)
        rel_norm = target.relative_to(self.workspace).as_posix()

        old_content = target.read_text(encoding="utf-8") if target.exists() else ""
        if rel_norm not in self.original_snapshots:
            self.original_snapshots[rel_norm] = old_content

        full_content = call.arguments.get("full_content")
        if isinstance(full_content, str):
            new_content = full_content
        else:
            search = str(call.arguments.get("search", ""))
            replace = str(call.arguments.get("replace", ""))
            if not search:
                return ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    success=False,
                    output="Provide either non-empty 'search'+'replace' or 'full_content'.",
                    failure_mode=FailureMode.TOOL_MISUSE,
                )
            if search not in old_content:
                return ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    success=False,
                    output=f"Search block not found in {rel_norm}. Re-read the file first.",
                    failure_mode=FailureMode.CONTEXT_MISS,
                )
            if old_content.count(search) > 1:
                return ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    success=False,
                    output=f"Search block matched multiple locations in {rel_norm}; add context.",
                    failure_mode=FailureMode.TOOL_MISUSE,
                )
            new_content = old_content.replace(search, replace, 1)

        assessment = inspect_patch_safety(
            rel_norm,
            old_content,
            new_content,
            allow_test_edits=self.allow_test_edits,
        )
        if assessment.blocked:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                success=False,
                output=f"Patch blocked by guardrail: {assessment.block_reason}",
                failure_mode=FailureMode.GUARDRAIL_BLOCKED,
            )
        if not assessment.syntax_valid:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                success=False,
                output=f"Patch rejected due to Python syntax error: {assessment.syntax_error}",
                failure_mode=FailureMode.SYNTAX_ERROR,
            )

        needs_hitl, reason = self.approval_broker.policy.requires_approval(assessment)
        if needs_hitl:
            async with self.tracer.span("hitl.wait_approval", stage="hitl") as h_span:
                decision = await self.approval_broker.request_approval(
                    run_id=self.run_id,
                    assessment=assessment,
                    reason=reason,
                )
                h_span.set_attribute("hitl.approved", decision.approved)
                if not decision.approved:
                    h_span.mark_failure(FailureMode.HITL_REJECTED, decision.comment)
                    return ToolResult(
                        tool_call_id=call.id,
                        name=call.name,
                        success=False,
                        output=f"HITL rejected patch: {decision.comment or reason}",
                        failure_mode=FailureMode.HITL_REJECTED,
                    )

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(new_content, encoding="utf-8")
        self.modified_files.add(rel_norm)
        self.refresh_retriever()
        self.tracer.emit_event(
            "patch_applied",
            {
                "path": rel_norm,
                "lines_changed": assessment.lines_changed,
                "diff": assessment.unified_diff,
            },
        )
        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            success=True,
            output=f"Patched {rel_norm} ({assessment.lines_changed} lines changed).\n"
            + assessment.unified_diff[:1500],
            metadata={"lines_changed": assessment.lines_changed},
        )

    async def _run_tests(self, call: ToolCall) -> ToolResult:
        command = str(call.arguments.get("command", "pytest -q"))
        res = await self.sandbox.run_command(
            workspace=self.workspace,
            command=command,
            timeout_sec=self.timeout_sec,
        )
        self.last_test_output = res.combined_output
        if res.timed_out:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                success=False,
                output=res.combined_output,
                failure_mode=FailureMode.SANDBOX_TIMEOUT,
                metadata={"exit_code": res.exit_code, "duration_ms": res.duration_ms},
            )
        passed = res.exit_code == 0
        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            success=passed,
            output=f"exit_code={res.exit_code} ({res.duration_ms}ms)\n{res.combined_output}",
            failure_mode=FailureMode.NONE if passed else FailureMode.TEST_FAILURE,
            metadata={"exit_code": res.exit_code, "duration_ms": res.duration_ms},
        )

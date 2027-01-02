"""Typer CLI entrypoint for running agents, eval suites, ablations, traces, and API server."""

from __future__ import annotations

import asyncio
import io
import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from forge_agent import __version__
from forge_agent.agents.orchestrator import run_benchmark_task, run_workspace_task
from forge_agent.cli_evals import register_eval_commands
from forge_agent.cli_research import register_research_commands
from forge_agent.core.config import ForgeSettings, get_settings
from forge_agent.core.models import AgentMode, ApprovalDecision, ApprovalRequest, RetrievalMode
from forge_agent.evals.tasks import get_builtin_tasks
from forge_agent.sandbox.hitl import ApprovalBroker, ApprovalPolicy
from forge_agent.sandbox.sarif import render_sarif_json
from forge_agent.toolkit import (
    WorkspaceAuditReport,
    audit_workspace,
    generate_mcp_client_config,
    locate_relevant_files,
)

app = typer.Typer(
    name="forge",
    help="Forge Agent CLI: polyglot RepoMap, bug localization, security audit, MCP server & UI.",
)
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"forge-agent {__version__}")
        raise typer.Exit()


@app.callback()
def main_callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            help="Show Forge Agent version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """Forge Agent developer tool and agentic coding CLI."""
    _ = version


async def _cli_hitl_prompt(req: ApprovalRequest) -> ApprovalDecision:
    title = f"HITL Approval Required: {req.summary}"
    console.print(Panel(req.diff_preview or "(empty diff)", title=title))
    console.print(f"[yellow]Reason:[/yellow] {req.reason}")
    ok = typer.confirm("Approve and apply this patch?", default=False)
    return ApprovalDecision(
        request_id=req.request_id,
        approved=ok,
        reviewer="cli-user",
        comment="Confirmed interactively" if ok else "Rejected in CLI",
    )


@app.command()
def run(
    task: Annotated[str, typer.Option(help="Builtin task ID to run.")] = "task_08_currency_ledger",
    workspace: Annotated[Path | None, typer.Option(help="Optional local repository path.")] = None,
    issue: Annotated[str, typer.Option(help="Issue description when using --workspace.")] = "",
    test_cmd: Annotated[str, typer.Option(help="Verification command.")] = "pytest -q",
    mode: Annotated[AgentMode, typer.Option(help="Agent pipeline mode.")] = AgentMode.MULTI_AGENT,
    retrieval: Annotated[
        RetrievalMode | None, typer.Option(help="Override retrieval strategy.")
    ] = None,
    hitl: Annotated[
        bool, typer.Option(help="Require interactive HITL approval before patching.")
    ] = False,
) -> None:
    """Run the coding agent pipeline on a builtin task or local repository."""
    settings = get_settings()
    broker = ApprovalBroker(
        policy=ApprovalPolicy(require_hitl=hitl, line_threshold=1),
        auto_handler=_cli_hitl_prompt if hitl else None,
    )

    async def _exec() -> None:
        if workspace is not None:
            metrics, spans = await run_workspace_task(
                workspace=workspace,
                issue_description=issue or "Fix failing tests in repository.",
                test_command=test_cmd,
                mode=mode,
                retrieval_mode=retrieval,
                approval_broker=broker,
                settings=settings,
            )
        else:
            tasks = {t.task_id: t for t in get_builtin_tasks()}
            if task not in tasks:
                raise typer.BadParameter(f"Unknown task {task!r}. Available: {', '.join(tasks)}")
            metrics, spans = await run_benchmark_task(
                task=tasks[task],
                mode=mode,
                retrieval_mode=retrieval,
                approval_broker=broker,
                settings=settings,
            )

        status = (
            "[green]PASSED[/green]"
            if metrics.resolved
            else f"[red]FAILED ({metrics.failure_mode.value})[/red]"
        )
        console.print(f"Run [bold]{metrics.run_id}[/bold] | Task: {metrics.task_id} | {status}")
        console.print(
            f"Mode: {metrics.mode.value} | Tokens: {metrics.usage.total_tokens} | "
            f"Cost: ${metrics.cost_usd:.5f} | Latency: {metrics.latency_ms:.1f}ms | "
            f"Spans: {len(spans)}"
        )
        if metrics.diff:
            console.print(Panel(metrics.diff, title="Unified Diff"))

    asyncio.run(_exec())


@app.command("locate")
def locate_cmd(
    query: Annotated[str, typer.Argument(help="Bug description, symbol, or feature query.")],
    workspace: Annotated[Path, typer.Argument(help="Repository path to search.")] = Path("."),
    mode: Annotated[
        RetrievalMode, typer.Option(help="Retrieval engine (hybrid_rrf, bm25, neural_bge, grep).")
    ] = RetrievalMode.HYBRID_RRF,
    top_k: Annotated[int, typer.Option(help="Number of top files to return.")] = 5,
    json_out: Annotated[bool, typer.Option("--json", help="Print machine-readable JSON.")] = False,
) -> None:
    """Rank repository files matching a bug description or query."""
    hits = locate_relevant_files(workspace=workspace, query=query, mode=mode, top_k=top_k)
    if json_out:
        typer.echo(json.dumps(hits, indent=2))
        return
    table = Table(title=f"Bug & Code Localization ({mode.value})")
    table.add_column("Rank", justify="right")
    table.add_column("File Path")
    table.add_column("Score", justify="right")
    table.add_column("Matched Symbols")
    for idx, hit in enumerate(hits, start=1):
        syms = ", ".join(hit.get("matched_symbols", [])[:4]) or "-"
        table.add_row(str(idx), str(hit["path"]), f"{hit['score']:.4f}", syms)
    console.print(table)


class AuditOutputFormat(StrEnum):
    """Supported output formats for `forge audit`."""

    TABLE = "table"
    JSON = "json"
    SARIF = "sarif"


def _render_audit_table(report: WorkspaceAuditReport, target_console: Console) -> None:
    target_console.print(
        f"[cyan]Workspace:[/cyan] {report.workspace} | "
        f"[cyan]Scanned:[/cyan] {report.files_scanned} files | "
        f"[cyan]Languages:[/cyan] {report.languages_detected} | "
        f"[cyan]Edges:[/cyan] {report.cross_file_edges}"
    )
    target_console.print(
        f"[bold]Findings:[/bold] high={report.high_risk_count}, "
        f"warnings={report.warning_count}"
    )
    if report.findings:
        table = Table(title="Forge Code & Security Audit")
        table.add_column("Severity")
        table.add_column("File")
        table.add_column("Rule")
        table.add_column("Detail")
        for f in report.findings[:25]:
            sev = "[red]HIGH[/red]" if f.severity == "high" else "[yellow]WARN[/yellow]"
            table.add_row(sev, f.path, f.rule, f.detail)
        target_console.print(table)


def _write_lf_report(path: Path, rendered: str, flag_name: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        normalized = rendered.replace("\r\n", "\n").replace("\r", "\n")
        path.write_text(normalized + "\n", encoding="utf-8", newline="\n")
    except OSError as exc:
        raise typer.BadParameter(f"Cannot write {flag_name} file {path}: {exc}") from exc


def _validate_audit_args(
    json_out: bool,
    output_format: AuditOutputFormat,
    output: Path | None,
    sarif_output: Path | None,
) -> AuditOutputFormat:
    if json_out and output_format == AuditOutputFormat.SARIF:
        raise typer.BadParameter("Cannot combine --json with --format sarif.")
    for flag_name, path in (("--output", output), ("--sarif-output", sarif_output)):
        if path is not None and path.exists() and path.is_dir():
            raise typer.BadParameter(f"{flag_name} path is a directory: {path}")
    return AuditOutputFormat.JSON if json_out else output_format


def _format_audit_report(
    report: WorkspaceAuditReport,
    eff_format: AuditOutputFormat,
    output: Path | None,
) -> str:
    if eff_format == AuditOutputFormat.JSON:
        return report.model_dump_json(indent=2)
    if eff_format == AuditOutputFormat.SARIF:
        return render_sarif_json(report, indent=2)
    if output is not None:
        buf = io.StringIO()
        _render_audit_table(report, Console(file=buf, no_color=True, width=120))
        return buf.getvalue().rstrip("\r\n")
    _render_audit_table(report, console)
    return ""


@app.command("audit")
def audit_cmd(
    workspace: Annotated[Path, typer.Argument(help="Repository path to audit.")] = Path("."),
    max_files: Annotated[int, typer.Option(help="Maximum source files to scan.")] = 80,
    include_tests: Annotated[
        bool, typer.Option("--include-tests", help="Also scan test/fixture files.")
    ] = False,
    strict: Annotated[
        bool, typer.Option("--strict", help="Exit with code 1 if high-risk findings are detected.")
    ] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Print machine-readable JSON.")] = False,
    output_format: Annotated[
        AuditOutputFormat,
        typer.Option("--format", help="Output format: table, json, or sarif."),
    ] = AuditOutputFormat.TABLE,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Write audit report to a file (UTF-8, LF)."),
    ] = None,
    sarif_output: Annotated[
        Path | None,
        typer.Option(
            "--sarif-output",
            help="Also write a SARIF v2.1.0 report from the same audit pass (UTF-8, LF).",
        ),
    ] = None,
) -> None:
    """Audit any repo for secrets, shell injection patterns, AST anti-patterns & hotspots."""
    eff_format = _validate_audit_args(json_out, output_format, output, sarif_output)
    report = audit_workspace(workspace=workspace, max_files=max_files, include_tests=include_tests)
    rendered = _format_audit_report(report, eff_format, output)

    if sarif_output is not None:
        sarif_rendered = (
            rendered
            if eff_format == AuditOutputFormat.SARIF
            else render_sarif_json(report, indent=2)
        )
        _write_lf_report(sarif_output, sarif_rendered, "--sarif-output")

    if output is not None:
        _write_lf_report(output, rendered, "--output")
    elif eff_format != AuditOutputFormat.TABLE:
        typer.echo(rendered)

    if strict and report.high_risk_count > 0:
        raise typer.Exit(code=1)


@app.command("mcp-config")
def mcp_config_cmd(
    client: Annotated[
        str, typer.Option(help="IDE target: all, claude, cursor, vscode, antigravity.")
    ] = "all",
    runner: Annotated[
        str, typer.Option(help="Executable runner: uvx, forge, or python.")
    ] = "uvx",
) -> None:
    """Generate copy-paste MCP server JSON snippets for AI coding IDEs."""
    try:
        cfg = generate_mcp_client_config(client=client, runner=runner)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(cfg, indent=2))


@app.command()
def mcp() -> None:
    """Start Forge Agent as a Model Context Protocol (MCP) stdio server."""
    from forge_agent.mcp_server import main as run_mcp

    run_mcp()


register_eval_commands(app, console)
register_research_commands(app, console)


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Bind port.")] = 8000,
) -> None:
    """Start the FastAPI observability dashboard and SSE agent control server."""
    from forge_agent.api.app import create_app

    cfg: ForgeSettings = get_settings()
    uvicorn.run(create_app(cfg), host=host, port=port)


if __name__ == "__main__":
    app()

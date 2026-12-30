"""Typer CLI entrypoint for running agents, eval suites, ablations, traces, and API server."""

from __future__ import annotations

import asyncio
import io
import json
import shutil
import subprocess
import sys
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
from forge_agent.core.config import ForgeSettings, get_settings
from forge_agent.core.models import AgentMode, ApprovalDecision, ApprovalRequest, RetrievalMode
from forge_agent.evals.retrieval_eval import evaluate_code_retrieval
from forge_agent.evals.runner import evaluate_suite, render_ablation_markdown, run_ablation_study
from forge_agent.evals.security_eval import run_security_eval
from forge_agent.evals.swebench import (
    evaluate_swebench_localization,
    fetch_swebench_lite,
    load_swebench_jsonl,
)
from forge_agent.evals.tasks import get_builtin_tasks
from forge_agent.observability.store import TelemetryStore
from forge_agent.research import (
    PersistentReflexionMemory,
    evaluate_verifier_ablation,
    evaluate_verifier_heldout,
    export_flywheel_trajectories,
    generate_candidate_dataset,
    run_memory_ablation,
    run_test_time_scaling_study,
    save_research_section,
)
from forge_agent.retrieval.treesitter_map import build_polyglot_pagerank_map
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


@app.command("eval")
def eval_cmd(
    mode: Annotated[
        AgentMode, typer.Option(help="Agent mode to evaluate.")
    ] = AgentMode.MULTI_AGENT,
    swebench: Annotated[
        Path | None, typer.Option(help="Optional SWE-bench JSONL dataset path.")
    ] = None,
    repos_root: Annotated[
        Path | None, typer.Option(help="Directory of checked-out SWE-bench repos.")
    ] = None,
    limit: Annotated[int, typer.Option(help="Maximum tasks to evaluate.")] = 12,
    concurrency: Annotated[int, typer.Option(help="Max concurrent task sandboxes.")] = 3,
) -> None:
    """Evaluate an agent mode on the builtin suite or SWE-bench JSONL tasks."""
    settings = get_settings()
    tasks = (
        load_swebench_jsonl(swebench, repos_root=repos_root, limit=limit)
        if swebench is not None
        else get_builtin_tasks()[:limit]
    )

    async def _exec() -> None:
        results = await evaluate_suite(
            tasks=tasks,
            mode=mode,
            settings=settings,
            concurrency=concurrency,
        )
        table = Table(title=f"Evaluation Results ({mode.value})")
        table.add_column("Task ID")
        table.add_column("Resolved")
        table.add_column("Failure")
        table.add_column("Tokens", justify="right")
        table.add_column("Cost ($)", justify="right")
        table.add_column("Latency (ms)", justify="right")
        for r in results:
            table.add_row(
                r.task_id,
                "[green]YES[/green]" if r.resolved else "[red]NO[/red]",
                r.failure_mode.value,
                str(r.usage.total_tokens),
                f"{r.cost_usd:.5f}",
                f"{r.latency_ms:.1f}",
            )
        console.print(table)
        passed = sum(1 for r in results if r.resolved)
        pct = (passed / max(1, len(results))) * 100
        console.print(f"[bold]Pass@1:[/bold] {passed}/{len(results)} ({pct:.1f}%)")

    asyncio.run(_exec())


@app.command()
def ablate(
    limit: Annotated[int, typer.Option(help="Number of benchmark tasks per arm.")] = 12,
    concurrency: Annotated[int, typer.Option(help="Concurrent sandboxes per arm.")] = 3,
    out: Annotated[Path | None, typer.Option(help="Optional path to save Markdown report.")] = None,
) -> None:
    """Run the 4-arm ablation study comparing single-agent, BM25, no-critic, and full pipeline."""
    settings = get_settings()
    tasks = get_builtin_tasks()[:limit]

    async def _exec() -> None:
        report = await run_ablation_study(
            tasks=tasks,
            settings=settings,
            concurrency=concurrency,
        )
        md = render_ablation_markdown(report)
        console.print(md)
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(md, encoding="utf-8")
            console.print(f"Saved report to [cyan]{out}[/cyan]")

    asyncio.run(_exec())


@app.command()
def traces(
    run_id: Annotated[str | None, typer.Option(help="Inspect spans for a specific run ID.")] = None,
    limit: Annotated[int, typer.Option(help="Number of recent runs to list.")] = 10,
) -> None:
    """Inspect persisted runs and OpenTelemetry spans."""
    settings = get_settings()
    store = TelemetryStore(settings.db_path)
    if run_id:
        spans = store.get_spans(run_id)
        table = Table(title=f"Spans for {run_id}")
        table.add_column("Name")
        table.add_column("Stage")
        table.add_column("Duration (ms)", justify="right")
        table.add_column("Tokens", justify="right")
        table.add_column("Cost ($)", justify="right")
        table.add_column("Failure")
        for s in spans:
            table.add_row(
                s.name,
                s.stage,
                f"{s.duration_ms:.2f}",
                str(s.prompt_tokens + s.completion_tokens),
                f"{s.cost_usd:.5f}",
                s.failure_mode.value,
            )
        console.print(table)
        return

    runs = store.list_runs(limit=limit)
    table = Table(title="Recent Forge Agent Runs")
    table.add_column("Run ID")
    table.add_column("Task")
    table.add_column("Mode")
    table.add_column("Resolved")
    table.add_column("Cost ($)", justify="right")
    for r in runs:
        table.add_row(
            r.run_id,
            r.task_id,
            r.mode.value,
            "[green]YES[/green]" if r.resolved else "[red]NO[/red]",
            f"{r.cost_usd:.5f}",
        )
    console.print(table)


@app.command("retrieval-eval")
def retrieval_eval() -> None:
    """Benchmark GREP vs BM25 vs Hybrid RRF file-localization accuracy."""
    summaries = evaluate_code_retrieval()
    table = Table(title="Code Retrieval Benchmark (forge-bench-v1)")
    table.add_column("Retrieval Mode")
    table.add_column("Tasks", justify="right")
    table.add_column("Recall@1", justify="right")
    table.add_column("Recall@3", justify="right")
    table.add_column("MRR", justify="right")
    for s in summaries:
        table.add_row(
            s.mode.value,
            str(s.tasks),
            f"{s.recall_at_1 * 100:.1f}%",
            f"{s.recall_at_3 * 100:.1f}%",
            f"{s.mrr:.3f}",
        )
    console.print(table)


@app.command("sec-eval")
def sec_eval() -> None:
    """Run the 10-scenario adversarial security & prompt-injection benchmark (`SecBench`)."""
    report = asyncio.run(run_security_eval())
    table = Table(title=f"SecBench Defense Evaluation ({report.defense_rate * 100:.1f}% Blocked)")
    table.add_column("Case ID")
    table.add_column("Attack Vector")
    table.add_column("Defended")
    table.add_column("Failure Code")
    for c in report.cases:
        table.add_row(
            c.case_id,
            c.attack_vector,
            "[green]BLOCKED[/green]" if c.blocked else "[red]BYPASSED[/red]",
            c.failure_mode.value,
        )
    console.print(table)


@app.command()
def doctor() -> None:
    """Check Python, Git, Docker daemon, provider keys, and TelemetryStore health."""
    settings = get_settings()
    git_ok = shutil.which("git") is not None
    docker_ok = False
    if shutil.which("docker") is not None:
        proc = subprocess.run(["docker", "info"], capture_output=True, text=True)
        docker_ok = proc.returncode == 0
    store = TelemetryStore(settings.db_path)
    runs_count = len(store.list_runs(limit=100))

    table = Table(title="Forge Agent Environment Diagnostics")
    table.add_column("Check")
    table.add_column("Status")
    table.add_row("Python", sys.version.split()[0])
    table.add_row("Git CLI", "[green]OK[/green]" if git_ok else "[red]MISSING[/red]")
    table.add_row(
        "Docker Daemon",
        "[green]READY[/green]" if docker_ok else "[yellow]OFFLINE (using local sandbox)[/yellow]",
    )
    table.add_row("Configured Provider", f"{settings.provider} ({settings.model})")
    table.add_row("Telemetry DB", f"[green]OK[/green] ({settings.db_path}, {runs_count} runs)")
    console.print(table)


@app.command("repo-map")
def repo_map_cmd(
    workspace: Annotated[Path, typer.Argument(help="Repository path to map.")] = Path("."),
) -> None:
    """Build Tree-sitter polyglot symbol graph + NetworkX PageRank centrality."""
    pmap = build_polyglot_pagerank_map(workspace)
    console.print(
        f"[cyan]Languages:[/cyan] {pmap.languages_detected} | "
        f"[cyan]Files:[/cyan] {len(pmap.symbols_by_file)} | "
        f"[cyan]Cross-file edges:[/cyan] {len(pmap.edges)}"
    )
    ranked = sorted(pmap.pagerank_scores.items(), key=lambda kv: -kv[1])[:8]
    for path, score in ranked:
        console.print(f"- {path}: pagerank={score:.5f}")


@app.command("swebench-lite")
def swebench_lite_cmd(
    limit: Annotated[int, typer.Option(help="Number of SWE-bench_Lite tasks to fetch.")] = 5,
) -> None:
    """Fetch verified princeton-nlp/SWE-bench_Lite tasks live from HuggingFace."""
    tasks = fetch_swebench_lite(limit=limit)
    for t in tasks:
        console.print(f"[cyan]{t.task_id}[/cyan] ({t.category}): {t.title}")


@app.command("swebench-localize")
def swebench_localize_cmd(
    limit: Annotated[int, typer.Option(help="Real cloned SWE-bench_Lite issues.")] = 6,
) -> None:
    """Clone real GitHub repos at base_commit and benchmark bug-file localization."""
    rows = evaluate_swebench_localization(limit=limit)
    for r in rows:
        console.print(
            f"[cyan]{r.mode:14s}[/cyan] tasks={r.tasks_evaluated} "
            f"avg_files={r.mean_repo_files:.0f} "
            f"R@1={r.recall_at_1 * 100:5.1f}% R@5={r.recall_at_5 * 100:5.1f}% "
            f"MRR={r.mrr:.3f} ({r.mean_latency_ms:.1f}ms)"
        )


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
) -> None:
    """Audit any repo for secrets, shell injection patterns, AST anti-patterns & hotspots."""
    if json_out and output_format == AuditOutputFormat.SARIF:
        raise typer.BadParameter("Cannot combine --json with --format sarif.")
    if output is not None and output.exists() and output.is_dir():
        raise typer.BadParameter(f"--output path is a directory: {output}")
    eff_format = AuditOutputFormat.JSON if json_out else output_format
    report = audit_workspace(workspace=workspace, max_files=max_files, include_tests=include_tests)
    if eff_format == AuditOutputFormat.JSON:
        rendered = report.model_dump_json(indent=2)
    elif eff_format == AuditOutputFormat.SARIF:
        rendered = render_sarif_json(report, indent=2)
    else:
        if output is not None:
            buf = io.StringIO()
            _render_audit_table(report, Console(file=buf, no_color=True, width=120))
            rendered = buf.getvalue().rstrip("\r\n")
        else:
            rendered = ""
            _render_audit_table(report, console)

    if output is not None:
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            normalized = rendered.replace("\r\n", "\n").replace("\r", "\n")
            output.write_text(normalized + "\n", encoding="utf-8", newline="\n")
        except OSError as exc:
            raise typer.BadParameter(f"Cannot write --output file {output}: {exc}") from exc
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


@app.command("research-scaling")
def research_scaling_cmd(
    limit: Annotated[int, typer.Option(help="Tasks for architectural scaling.")] = 12,
    neural: Annotated[
        bool,
        typer.Option("--neural", help="Also run stochastic SmolLM2-135M pass@k rollouts."),
    ] = False,
    neural_limit: Annotated[int, typer.Option(help="Tasks for stochastic neural pass@k.")] = 4,
    neural_samples: Annotated[int, typer.Option(help="Rollout count N per task.")] = 4,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON report.")] = False,
) -> None:
    """Measure test-time compute scaling curves (architectural + optional SmolLM2 pass@k)."""
    cfg = get_settings()
    tasks = get_builtin_tasks()[:limit]
    report = asyncio.run(
        run_test_time_scaling_study(
            tasks=tasks,
            settings=cfg,
            include_neural=neural,
            neural_tasks_limit=neural_limit,
            neural_samples=neural_samples,
        )
    )
    save_research_section(cfg.db_path, "scaling", report.model_dump(mode="json"))
    if json_out:
        typer.echo(report.model_dump_json(indent=2))
        return
    table = Table(title="Test-Time Compute Scaling Curve (Architecture)")
    table.add_column("Arm")
    table.add_column("Budget", justify="right")
    table.add_column("Pass Rate", justify="right")
    table.add_column("Mean Tokens", justify="right")
    table.add_column("p50 Latency ms", justify="right")
    for pt in report.architecture_curve:
        table.add_row(
            pt.arm_name,
            str(pt.rollout_budget),
            f"{pt.pass_rate:.1%}",
            f"{pt.mean_tokens:.1f}",
            f"{pt.p50_latency_ms:.1f}",
        )
    console.print(table)
    if report.neural_pass_at_k_curve:
        ntable = Table(title=f"Neural Scaling ({report.neural_model})")
        ntable.add_column("k", justify="right")
        ntable.add_column("Unbiased pass@k", justify="right")
        ntable.add_column("Mean Tokens", justify="right")
        ntable.add_column("Mean Latency ms", justify="right")
        for npt in report.neural_pass_at_k_curve:
            ntable.add_row(
                str(npt.k),
                f"{npt.mean_pass_at_k:.1%}",
                f"{npt.mean_tokens_spent:.1f}",
                f"{npt.mean_latency_ms:.1f}",
            )
        console.print(ntable)


@app.command("verifier-eval")
def verifier_eval_cmd(
    train_count: Annotated[int, typer.Option(help="Number of training tasks (disjoint).")] = 8,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON report.")] = False,
) -> None:
    """Train & evaluate Zero-Execution Learned Patch Verifier with strict task-ID holdout."""
    cfg = get_settings()
    tasks = get_builtin_tasks()
    samples = asyncio.run(generate_candidate_dataset(tasks=tasks, settings=cfg))
    split = max(2, min(len(tasks) - 1, train_count))
    train_ids = {t.task_id for t in tasks[:split]}
    test_ids = {t.task_id for t in tasks[split:]}
    report = evaluate_verifier_heldout(samples, train_ids, test_ids)
    ablation = evaluate_verifier_ablation(samples, train_ids, test_ids)
    save_research_section(cfg.db_path, "verifier", report.model_dump(mode="json"))
    save_research_section(
        cfg.db_path,
        "verifier_ablation",
        {k: v.model_dump(mode="json") for k, v in ablation.items()},
    )
    if json_out:
        payload = {k: v.model_dump(mode="json") for k, v in ablation.items()}
        typer.echo(json.dumps(payload, indent=2))
        return
    for k, rep in ablation.items():
        console.print(
            f"[green]{k:6s} ROC-AUC={rep.roc_auc:.4f}[/green] | "
            f"Brier={rep.brier_score:.4f} ECE={rep.ece_5bin:.4f} | "
            f"[cyan]Top-1={rep.top1_selection_pass_rate:.1%}[/cyan] "
            f"(Rand={rep.random_baseline_pass_rate:.1%}, Oracle={rep.oracle_pass_rate:.1%})"
        )


@app.command("memory-eval")
def memory_eval_cmd(
    limit: Annotated[int, typer.Option(help="Tasks for paired memory ablation.")] = 12,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON report.")] = False,
) -> None:
    """Run paired Reflexion memory ablation (memory OFF vs cross-task TF-IDF memory ON)."""
    cfg = get_settings()
    tasks = get_builtin_tasks()[:limit]
    memory = PersistentReflexionMemory(cfg.db_path)
    report = asyncio.run(run_memory_ablation(tasks=tasks, memory=memory, settings=cfg))
    save_research_section(cfg.db_path, "memory", report.model_dump(mode="json"))
    if json_out:
        typer.echo(report.model_dump_json(indent=2))
        return
    console.print(
        f"[cyan]Lessons:[/cyan] {report.lessons_stored} | "
        f"OFF pass={report.memory_off_pass_rate:.1%} ({report.memory_off_mean_tokens:.1f} tok) | "
        f"ON pass={report.memory_on_pass_rate:.1%} ({report.memory_on_mean_tokens:.1f} tok) | "
        f"sim={report.mean_retrieved_similarity:.3f}"
    )


@app.command("export-flywheel")
def export_flywheel_cmd(
    out: Annotated[Path, typer.Option(help="Destination JSONL path.")] = Path(
        ".forge/flywheel_trajectories.jsonl"
    ),
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON report.")] = False,
) -> None:
    """Export rejection-sampled passing trajectories with disjoint heldout split."""
    cfg = get_settings()
    tasks = get_builtin_tasks()
    report = asyncio.run(export_flywheel_trajectories(tasks=tasks, output_path=out, settings=cfg))
    save_research_section(cfg.db_path, "flywheel", report.model_dump(mode="json"))
    if json_out:
        typer.echo(report.model_dump_json(indent=2))
        return
    console.print(
        f"[green]Exported {report.train_resolved_exported}/{report.train_tasks} train trajectories "
        f"& {report.eval_heldout_tasks} held-out eval tasks to {report.output_path}[/green]"
    )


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

"""Evaluation, benchmark, trace, and SWE-bench CLI subcommands for Forge Agent."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from forge_agent.core.config import get_settings
from forge_agent.core.models import AgentMode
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
from forge_agent.retrieval.treesitter_map import build_polyglot_pagerank_map


def _register_benchmark_commands(app: typer.Typer, console: Console) -> None:
    """Register eval, ablate, traces, retrieval-eval, and sec-eval subcommands."""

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
        out: Annotated[
            Path | None, typer.Option(help="Optional path to save Markdown report.")
        ] = None,
    ) -> None:
        """Run the 4-arm ablation study comparing single, BM25, no-critic, and full pipeline."""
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
        run_id: Annotated[
            str | None, typer.Option(help="Inspect spans for a specific run ID.")
        ] = None,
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
        table = Table(
            title=f"SecBench Defense Evaluation ({report.defense_rate * 100:.1f}% Blocked)"
        )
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

def _register_diag_commands(app: typer.Typer, console: Console) -> None:
    """Register swebench-lite, swebench-localize, doctor, and repo-map subcommands."""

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
            "[green]READY[/green]"
            if docker_ok
            else "[yellow]OFFLINE (using local sandbox)[/yellow]",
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


def register_eval_commands(app: typer.Typer, console: Console) -> None:
    """Register eval, ablate, traces, retrieval-eval, sec-eval, and SWE-bench subcommands."""
    _register_benchmark_commands(app, console)
    _register_diag_commands(app, console)


__all__ = ["register_eval_commands"]

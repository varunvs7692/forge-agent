"""Research benchmark subcommands registered onto the main Forge Agent Typer CLI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from forge_agent.core.config import get_settings
from forge_agent.evals.tasks import get_builtin_tasks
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


def register_research_commands(app: typer.Typer, console: Console) -> None:
    """Register research-scaling, verifier-eval, memory-eval, and export-flywheel commands."""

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
            f"OFF pass={report.memory_off_pass_rate:.1%} ({report.memory_off_mean_tokens:.1f} tok) "
            f"| ON pass={report.memory_on_pass_rate:.1%} ({report.memory_on_mean_tokens:.1f} tok) "
            f"| sim={report.mean_retrieved_similarity:.3f}"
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
        report = asyncio.run(
            export_flywheel_trajectories(tasks=tasks, output_path=out, settings=cfg)
        )
        save_research_section(cfg.db_path, "flywheel", report.model_dump(mode="json"))
        if json_out:
            typer.echo(report.model_dump_json(indent=2))
            return
        console.print(
            f"[green]Exported {report.train_resolved_exported}/{report.train_tasks} train "
            f"trajectories & {report.eval_heldout_tasks} held-out eval tasks to "
            f"{report.output_path}[/green]"
        )


__all__ = ["register_research_commands"]

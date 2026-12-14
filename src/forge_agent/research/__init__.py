"""Research suite for forge-agent: test-time compute scaling, memory, verifier, flywheel."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from forge_agent.research.flywheel import (
    FlywheelExportReport,
    FlywheelTrajectory,
    export_flywheel_trajectories,
    extract_minimal_search_replace,
)
from forge_agent.research.memory import (
    MemoryAblationReport,
    PersistentReflexionMemory,
    ReflexionLesson,
    run_memory_ablation,
)
from forge_agent.research.scaling_eval import (
    NeuralScalingPoint,
    ScalingStudyReport,
    run_neural_pass_at_k_eval,
    run_test_time_scaling_study,
    unbiased_pass_at_k,
)
from forge_agent.research.verifier import (
    CandidateSample,
    LearnedPatchVerifier,
    VerifierEvalReport,
    evaluate_verifier_ablation,
    evaluate_verifier_heldout,
    extract_patch_features,
    generate_candidate_dataset,
)


def research_summary_path(db_path: Path | str) -> Path:
    """Resolve JSON cache file alongside SQLite telemetry db."""
    return Path(db_path).parent / "research_summary.json"


def load_research_summary(db_path: Path | str) -> dict[str, Any]:
    """Load persisted forge-agent research results if present."""
    path = research_summary_path(db_path)
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_research_section(db_path: Path | str, section: str, payload: dict[str, Any]) -> Path:
    """Update a named section in research_summary.json atomically."""
    path = research_summary_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    current = load_research_summary(db_path)
    current[section] = payload
    path.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return path


__all__ = [
    "CandidateSample",
    "FlywheelExportReport",
    "FlywheelTrajectory",
    "LearnedPatchVerifier",
    "MemoryAblationReport",
    "NeuralScalingPoint",
    "PersistentReflexionMemory",
    "ReflexionLesson",
    "ScalingStudyReport",
    "VerifierEvalReport",
    "evaluate_verifier_ablation",
    "evaluate_verifier_heldout",
    "export_flywheel_trajectories",
    "extract_minimal_search_replace",
    "extract_patch_features",
    "generate_candidate_dataset",
    "load_research_summary",
    "research_summary_path",
    "run_memory_ablation",
    "run_neural_pass_at_k_eval",
    "run_test_time_scaling_study",
    "save_research_section",
    "unbiased_pass_at_k",
]

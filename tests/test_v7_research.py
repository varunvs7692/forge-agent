"""Tests for forge-agent research module: scaling, memory, verifier, flywheel."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from forge_agent.api.app import create_app
from forge_agent.core.config import ForgeSettings
from forge_agent.core.models import LLMMessage, LLMResponse, TokenUsage
from forge_agent.evals.tasks import get_builtin_tasks
from forge_agent.providers.base import LLMProvider
from forge_agent.research import (
    PersistentReflexionMemory,
    evaluate_verifier_ablation,
    evaluate_verifier_heldout,
    export_flywheel_trajectories,
    extract_patch_features,
    generate_candidate_dataset,
    run_memory_ablation,
    run_neural_pass_at_k_eval,
    run_test_time_scaling_study,
    unbiased_pass_at_k,
)


class _MockStochasticPatchProvider(LLMProvider):
    """Deterministic mock provider alternating invalid & valid patches across k rollouts."""

    model = "mock-slm-135m"

    def __init__(self) -> None:
        self._calls = 0

    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, object]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        stage: str = "agent",
    ) -> LLMResponse:
        del tools, temperature, max_tokens, stage
        self._calls += 1
        # Odd attempts fail syntax / bad patch; even attempts emit exact valid search/replace
        if self._calls % 2 == 1:
            content = "```python\ndef broken_syntax(:\n    pass\n```"
        else:
            content = json.dumps(
                {
                    "search": (
                        "    start = max(1, cursor)\n"
                        "    end = start + limit\n"
                        "    slice_items = records[start:end]\n"
                        "    has_next = len(records) >= end"
                    ),
                    "replace": (
                        "    start = max(0, cursor)\n"
                        "    end = start + limit\n"
                        "    slice_items = records[start:end]\n"
                        "    has_next = len(records) > end"
                    ),
                }
            )
        return LLMResponse(
            content=content,
            usage=TokenUsage(prompt_tokens=40, completion_tokens=30),
            model=self.model,
            latency_ms=4.0,
        )


def test_unbiased_pass_at_k_math() -> None:
    assert unbiased_pass_at_k(4, 0, 1) == 0.0
    assert unbiased_pass_at_k(4, 4, 1) == 1.0
    assert unbiased_pass_at_k(4, 2, 1) == pytest.approx(0.5)
    # 1 - C(2, 2)/C(4, 2) = 1 - 1/6 = 0.8333
    assert unbiased_pass_at_k(4, 2, 2) == pytest.approx(0.8333)
    # Guaranteed pass when n - c < k
    assert unbiased_pass_at_k(4, 2, 3) == 1.0


@pytest.mark.asyncio
async def test_persistent_reflexion_memory_and_ablation(tmp_path: Path) -> None:
    db_path = tmp_path / "telemetry.db"
    mem = PersistentReflexionMemory(db_path)
    mem.record_lesson(
        task_id="task_a",
        category="caching",
        issue_summary="TTL LRU eviction ignores recency move_to_end",
        failure_mode="test_failure",
        lesson_text="Call move_to_end on key hits and evict expired entries.",
        resolved_after=True,
    )
    mem.record_lesson(
        task_id="task_b",
        category="security",
        issue_summary="Webhook sha256 signature verification skew error",
        failure_mode="none",
        lesson_text="Use hmac.compare_digest after checking timestamp skew.",
        resolved_after=True,
    )
    assert mem.count() == 2
    hits = mem.retrieve_similar(
        "cache key expiry and move_to_end eviction",
        top_k=2,
        exclude_task_id="task_b",
    )
    assert hits and hits[0][0].task_id == "task_a"
    assert all(les.task_id != "task_b" for les, _ in hits)

    tasks = get_builtin_tasks()[:2]
    cfg = ForgeSettings(db_path=str(db_path), trace_jsonl_path=str(tmp_path / "traces.jsonl"))
    report = await run_memory_ablation(tasks=tasks, memory=mem, settings=cfg)
    assert report.dataset_size == 2
    assert report.lessons_stored == 2
    assert 0.0 <= report.memory_on_pass_rate <= 1.0


@pytest.mark.asyncio
async def test_learned_patch_verifier_strict_holdout(tmp_path: Path) -> None:
    tasks = get_builtin_tasks()[:3]
    cfg = ForgeSettings(db_path=str(tmp_path / "telemetry.db"))
    samples = await generate_candidate_dataset(tasks=tasks, settings=cfg)
    assert len(samples) >= 15

    train_ids = {t.task_id for t in tasks[:2]}
    test_ids = {t.task_id for t in tasks[2:]}

    # Must reject overlapping train/test IDs to enforce zero leakage
    with pytest.raises(ValueError, match="leakage"):
        evaluate_verifier_heldout(samples, train_ids, train_ids | test_ids)

    report = evaluate_verifier_heldout(samples, train_ids, test_ids)
    assert report.train_positives >= 1
    assert report.test_positives >= 1
    assert report.roc_auc >= 0.70
    assert 0.0 <= report.brier_score <= 1.0
    assert set(report.feature_weights)  # non-empty learned weights

    ablation = evaluate_verifier_ablation(samples, train_ids, test_ids)
    assert set(ablation) == {"logreg", "gbdt"}

    feats = extract_patch_features("broken", {"a.py": "x = 1\n"}, {"a.py": "def f(:\n"})
    assert feats[0] == 0.0  # syntax_valid is False


@pytest.mark.asyncio
async def test_scaling_study_and_mock_neural_pass_at_k(tmp_path: Path) -> None:
    tasks = get_builtin_tasks()[:2]
    cfg = ForgeSettings(db_path=str(tmp_path / "telemetry.db"))
    curve, breakdowns, meta = await run_neural_pass_at_k_eval(
        tasks=tasks[:1],
        provider=_MockStochasticPatchProvider(),
        settings=cfg,
        n_samples=4,
        ks=(1, 2, 4),
    )
    assert len(curve) == 3
    assert meta["ast_valid_rate"] == pytest.approx(0.5)
    assert breakdowns[0].correct_count == 2
    assert curve[0].mean_pass_at_k == pytest.approx(0.5)
    assert curve[-1].mean_pass_at_k == 1.0

    study = await run_test_time_scaling_study(tasks=tasks[:1], settings=cfg, include_neural=False)
    assert len(study.architecture_curve) == 4


@pytest.mark.asyncio
async def test_flywheel_export_and_research_api(tmp_path: Path) -> None:
    tasks = get_builtin_tasks()[:3]
    cfg = ForgeSettings(db_path=str(tmp_path / "telemetry.db"))
    out_jsonl = tmp_path / "fw.jsonl"
    export_report = await export_flywheel_trajectories(
        tasks=tasks,
        output_path=out_jsonl,
        train_ratio=0.67,
        settings=cfg,
    )
    assert export_report.train_tasks == 2
    assert export_report.eval_heldout_tasks == 1
    assert set(export_report.train_task_ids).isdisjoint(set(export_report.eval_task_ids))
    raw_lines = [ln for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln]
    lines = [json.loads(ln) for ln in raw_lines]
    assert all(rec["resolved"] for rec in lines if rec["split"] == "train")
    train_rec = next(r for r in lines if r["split"] == "train")
    dh = json.loads(train_rec["diff_hunk_completion"])
    patched = train_rec["buggy_code"].replace(dh["search"], dh["replace"], 1)
    assert patched == train_rec["fixed_code"]

    app = create_app(cfg)
    client = TestClient(app)
    res_post = client.post("/api/research/run?limit=3")
    assert res_post.status_code == 200
    body = res_post.json()
    assert "scaling" in body and "verifier" in body and "memory" in body

    res_get = client.get("/api/research/summary")
    assert res_get.status_code == 200
    assert res_get.json()["reflexion_lessons_count"] >= 3


@pytest.mark.slow
@pytest.mark.asyncio
async def test_real_smollm2_neural_pass_at_k_slow(tmp_path: Path) -> None:
    tasks = get_builtin_tasks()[:1]
    cfg = ForgeSettings(db_path=str(tmp_path / "telemetry.db"))
    curve, _breakdowns, meta = await run_neural_pass_at_k_eval(
        tasks=tasks,
        settings=cfg,
        n_samples=2,
        max_tokens=96,
        ks=(1, 2),
    )
    assert meta["model"] == "HuggingFaceTB/SmolLM2-135M-Instruct"
    assert len(curve) == 2

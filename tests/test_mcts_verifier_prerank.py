"""Unit tests for optional zero-execution LearnedPatchVerifier pre-ranking in MCTS."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from forge_agent.agents.tree_search import run_mcts_tree_search
from forge_agent.core.config import ForgeSettings
from forge_agent.core.models import (
    FailureMode,
    LLMMessage,
    LLMResponse,
    TokenUsage,
    ToolCall,
)
from forge_agent.observability.tracer import RunTracer
from forge_agent.research.verifier import (
    CandidateSample,
    LearnedPatchVerifier,
    extract_patch_features,
)
from forge_agent.retrieval.hybrid_retriever import HybridCodeRetriever, RetrievalResult
from forge_agent.sandbox.runner import SandboxExecutionResult


@pytest.fixture(autouse=True)
def _no_hf_neural_rerank(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep MCTS unit tests strictly offline with zero HuggingFace downloads."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def _offline_rerank(
        self: HybridCodeRetriever,
        query: str,
        scored: list[tuple[float, int, float, list[str]]],
        bm25: list[float],
        top_k: int,
    ) -> list[RetrievalResult]:
        del query
        return [
            RetrievalResult(
                path=self.docs[idx].path,
                score=round(total, 5),
                bm25_score=round(bm25[idx], 4),
                ast_bonus=round(ast_bonus, 5),
                matched_symbols=syms[:8],
                content=self.docs[idx].content,
            )
            for total, idx, ast_bonus, syms in scored[:top_k]
        ]

    monkeypatch.setattr(HybridCodeRetriever, "_neural_rerank", _offline_rerank)

ISSUE_TEXT = "Fix divide_safe zero divisor guard so ValueError is raised cleanly."
BUGGY_CODE = (
    "def divide_safe(numerator: int, denominator: int) -> float:\n"
    "    return numerator / denominator\n"
)
GOOD_FIX_CODE = (
    "def divide_safe(numerator: int, denominator: int) -> float:\n"
    "    if denominator == 0:\n"
    "        raise ValueError('denominator must not be zero')\n"
    "    return numerator / denominator\n"
)
COMMENT_ONLY_CODE = "# reviewed divide_safe\n" + BUGGY_CODE
ANTIPATTERN_CODE = (
    "def divide_safe(numerator: int, denominator: int) -> float:\n"
    "    try:\n"
    "        return numerator / denominator\n"
    "    except:\n"
    "        return 0.0\n"
)
TEST_CODE = (
    "from pkg.calc import divide_safe\n\n"
    "def test_divide_safe():\n"
    "    assert divide_safe(6, 2) == 3.0\n"
)


def _fit_real_verifier() -> LearnedPatchVerifier:
    before = {"pkg/calc.py": BUGGY_CODE, "tests/test_calc.py": TEST_CODE}
    positives = [
        {"pkg/calc.py": GOOD_FIX_CODE, "tests/test_calc.py": TEST_CODE},
        {
            "pkg/calc.py": (
                "def divide_safe(numerator: int, denominator: int) -> float:\n"
                "    if not denominator:\n"
                "        raise ValueError('zero denominator')\n"
                "    return numerator / denominator\n"
            ),
            "tests/test_calc.py": TEST_CODE,
        },
        {
            "pkg/calc.py": (
                "def divide_safe(numerator: int, denominator: int) -> float:\n"
                "    if denominator == 0 or not isinstance(denominator, int):\n"
                "        raise ValueError('invalid denominator')\n"
                "    return numerator / denominator\n"
            ),
            "tests/test_calc.py": TEST_CODE,
        },
    ]
    negatives = [
        dict(before),
        {"pkg/calc.py": COMMENT_ONLY_CODE, "tests/test_calc.py": TEST_CODE},
        {"pkg/calc.py": ANTIPATTERN_CODE, "tests/test_calc.py": TEST_CODE},
    ]
    samples: list[CandidateSample] = []
    for idx, after in enumerate(positives):
        samples.append(
            CandidateSample(
                sample_id=f"pos_{idx}",
                task_id=f"train_pos_{idx}",
                candidate_kind="good_fix",
                resolved=True,
                features=extract_patch_features(ISSUE_TEXT, before, after),
            )
        )
    for idx, after in enumerate(negatives):
        samples.append(
            CandidateSample(
                sample_id=f"neg_{idx}",
                task_id=f"train_neg_{idx}",
                candidate_kind="weak_patch",
                resolved=False,
                features=extract_patch_features(ISSUE_TEXT, before, after),
            )
        )
    verifier = LearnedPatchVerifier(random_state=42, model_kind="logreg")
    verifier.fit(samples)
    return verifier


def _make_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "repo"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "calc.py").write_text(BUGGY_CODE, encoding="utf-8")
    (ws / "tests" / "test_calc.py").write_text(TEST_CODE, encoding="utf-8")
    return ws


class _ScriptedPatchProvider:
    """Emits one predetermined full-content patch per MCTS rollout."""

    model = "scripted-test-provider"

    def __init__(self, patches: Sequence[str | None]) -> None:
        self._patches = patches
        self.planner_calls = 0
        self._current_idx = -1
        self._patched_rollouts: set[int] = set()

    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, object]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        stage: str = "agent",
    ) -> LLMResponse:
        del messages, tools, temperature, max_tokens
        usage = TokenUsage(prompt_tokens=10, completion_tokens=10)
        if stage == "planner":
            self.planner_calls += 1
            self._current_idx += 1
            return LLMResponse(content="plan", usage=usage, model=self.model, latency_ms=1.0)
        if stage == "critic":
            return LLMResponse(content="refine", usage=usage, model=self.model, latency_ms=1.0)
        if (
            self._current_idx not in self._patched_rollouts
            and 0 <= self._current_idx < len(self._patches)
        ):
            self._patched_rollouts.add(self._current_idx)
            patch = self._patches[self._current_idx]
            if patch is not None:
                tc = ToolCall(
                    id=f"patch_{self._current_idx}",
                    name="apply_patch",
                    arguments={"path": "pkg/calc.py", "full_content": patch},
                )
                return LLMResponse(
                    content="applying candidate",
                    tool_calls=[tc],
                    usage=usage,
                    model=self.model,
                    latency_ms=1.0,
                )
        return LLMResponse(content="done", usage=usage, model=self.model, latency_ms=1.0)


class _RecordingSandbox:
    """Records every sandbox invocation and the file content seen on disk."""

    name = "recording"

    def __init__(self, passing_substrings: tuple[str, ...] = ()) -> None:
        self._passing = passing_substrings
        self.observed_contents: list[str] = []

    @property
    def call_count(self) -> int:
        return len(self.observed_contents)

    async def run_command(
        self, workspace: Path, command: str, timeout_sec: int = 30
    ) -> SandboxExecutionResult:
        del timeout_sec
        calc_path = workspace / "pkg" / "calc.py"
        content = calc_path.read_text(encoding="utf-8") if calc_path.exists() else ""
        self.observed_contents.append(content)
        passed = any(token in content for token in self._passing)
        return SandboxExecutionResult(
            command=command,
            exit_code=0 if passed else 1,
            stdout="1 passed" if passed else "",
            stderr="" if passed else "AssertionError: missing guard",
            timed_out=False,
            duration_ms=1.0,
            backend=self.name,
        )


@pytest.mark.asyncio
async def test_mcts_default_none_preserves_existing_behavior(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    cfg = ForgeSettings(db_path=tmp_path / "mcts.db", max_repairs=0)
    provider = _ScriptedPatchProvider([COMMENT_ONLY_CODE, GOOD_FIX_CODE, ANTIPATTERN_CODE])
    sandbox = _RecordingSandbox(passing_substrings=("raise ValueError",))
    tracer = RunTracer(run_id="default_none")

    outcome, files, diff_txt, trace_nodes = await run_mcts_tree_search(
        workspace=ws,
        issue_description=ISSUE_TEXT,
        test_command="pytest -q",
        provider=provider,
        sandbox=sandbox,
        tracer=tracer,
        cfg=cfg,
        max_rollouts=3,
    )

    assert outcome.failure_mode == FailureMode.NONE
    assert files == ["pkg/calc.py"]
    assert "ValueError" in diff_txt
    # Existing sequential order: rollout 0 fails, rollout 1 passes and stops early
    assert [n["rollout"] for n in trace_nodes] == [0, 1]
    assert "verifier_score" not in trace_nodes[0]
    assert "verifier_rank" not in trace_nodes[0]
    assert "sandbox_verified" not in trace_nodes[0]
    assert (ws / "pkg" / "calc.py").read_text(encoding="utf-8") == GOOD_FIX_CODE
    # 2 rollouts * 3 calls (baseline + verify inside run_multi_agent + final verify) = 6
    assert sandbox.call_count == 6
    assert sandbox.observed_contents[0] == BUGGY_CODE
    assert "reviewed divide_safe" in sandbox.observed_contents[1]
    assert sandbox.observed_contents[4] == GOOD_FIX_CODE


@pytest.mark.asyncio
async def test_mcts_verifier_prerank_orders_high_before_low_candidates(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    cfg = ForgeSettings(db_path=tmp_path / "prerank.db", max_repairs=0)
    verifier = _fit_real_verifier()
    # Rollout 0: antipattern (low), Rollout 1: comment-only (low), Rollout 2: good fix (high)
    provider = _ScriptedPatchProvider([ANTIPATTERN_CODE, COMMENT_ONLY_CODE, GOOD_FIX_CODE])
    sandbox = _RecordingSandbox(passing_substrings=("raise ValueError",))
    tracer = RunTracer(run_id="prerank_order")

    outcome, files, _diff_txt, trace_nodes = await run_mcts_tree_search(
        workspace=ws,
        issue_description=ISSUE_TEXT,
        test_command="pytest -q",
        provider=provider,
        sandbox=sandbox,
        tracer=tracer,
        cfg=cfg,
        max_rollouts=3,
        verifier=verifier,
    )

    assert outcome.failure_mode == FailureMode.NONE
    assert files == ["pkg/calc.py"]
    assert len(trace_nodes) == 3
    assert trace_nodes[0]["rollout"] == 2
    assert trace_nodes[0]["verifier_rank"] == 1
    assert trace_nodes[0]["sandbox_verified"] is True
    assert trace_nodes[0]["resolved"] is True
    scores = [float(str(n["verifier_score"])) for n in trace_nodes]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > scores[1]
    assert scores[0] > scores[2]
    assert trace_nodes[1]["sandbox_verified"] is False
    assert trace_nodes[2]["sandbox_verified"] is False
    # Sandbox saw ONLY the highest-scoring patch (rollout 2), never the low-scoring ones
    assert sandbox.call_count == 1
    assert sandbox.observed_contents[0] == GOOD_FIX_CODE
    assert (ws / "pkg" / "calc.py").read_text(encoding="utf-8") == GOOD_FIX_CODE
    assert any(sp.name == "mcts.verifier_prerank" for sp in tracer.flush())


@pytest.mark.asyncio
async def test_mcts_verifier_top_k_budget_drops_sandbox_calls(tmp_path: Path) -> None:
    verifier = _fit_real_verifier()
    cfg = ForgeSettings(db_path=tmp_path / "budget.db", max_repairs=0)
    patches = [ANTIPATTERN_CODE, COMMENT_ONLY_CODE, GOOD_FIX_CODE]

    # Unranked baseline: all candidates fail pytest, running all 3 rollouts end-to-end
    ws_base = _make_workspace(tmp_path / "base")
    sb_base = _RecordingSandbox(passing_substrings=())
    await run_mcts_tree_search(
        workspace=ws_base,
        issue_description=ISSUE_TEXT,
        test_command="pytest -q",
        provider=_ScriptedPatchProvider(patches),
        sandbox=sb_base,
        tracer=RunTracer(run_id="base_no_verifier"),
        cfg=cfg,
        max_rollouts=3,
    )

    # Verifier enabled without top-k cap: zero deferred calls, 3 ranked sandbox checks
    ws_full = _make_workspace(tmp_path / "full")
    sb_full = _RecordingSandbox(passing_substrings=())
    _, _, _, nodes_full = await run_mcts_tree_search(
        workspace=ws_full,
        issue_description=ISSUE_TEXT,
        test_command="pytest -q",
        provider=_ScriptedPatchProvider(patches),
        sandbox=sb_full,
        tracer=RunTracer(run_id="verifier_full"),
        cfg=cfg,
        max_rollouts=3,
        verifier=verifier,
    )

    # Verifier enabled with top-k=1 budget: only rank-1 candidate hits sandbox
    ws_topk = _make_workspace(tmp_path / "topk")
    sb_topk = _RecordingSandbox(passing_substrings=())
    out_topk, _, _, nodes_topk = await run_mcts_tree_search(
        workspace=ws_topk,
        issue_description=ISSUE_TEXT,
        test_command="pytest -q",
        provider=_ScriptedPatchProvider(patches),
        sandbox=sb_topk,
        tracer=RunTracer(run_id="verifier_topk"),
        cfg=cfg,
        max_rollouts=3,
        verifier=verifier,
        sandbox_verify_top_k=1,
    )

    assert sb_base.call_count == 9
    assert sb_full.call_count == 3
    assert sb_topk.call_count == 1
    assert sb_topk.call_count < sb_full.call_count < sb_base.call_count
    assert sb_topk.observed_contents[0] == GOOD_FIX_CODE
    assert out_topk.failure_mode == FailureMode.TEST_FAILURE
    assert sum(bool(n["sandbox_verified"]) for n in nodes_full) == 3
    assert sum(bool(n["sandbox_verified"]) for n in nodes_topk) == 1
    assert [n["verifier_rank"] for n in nodes_topk] == [1, 2, 3]


@pytest.mark.asyncio
async def test_mcts_verifier_edge_cases(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    cfg = ForgeSettings(db_path=tmp_path / "edge.db", max_repairs=0)
    sandbox = _RecordingSandbox(passing_substrings=("raise ValueError",))

    # Invalid top-k budget rejected cleanly
    with pytest.raises(ValueError, match="sandbox_verify_top_k"):
        await run_mcts_tree_search(
            workspace=ws,
            issue_description=ISSUE_TEXT,
            test_command="pytest -q",
            provider=_ScriptedPatchProvider([]),
            sandbox=sandbox,
            tracer=RunTracer(run_id="bad_topk"),
            cfg=cfg,
            sandbox_verify_top_k=0,
        )

    # Unfitted verifier fails fast before any LLM or sandbox call
    unfitted = LearnedPatchVerifier()
    provider_unused = _ScriptedPatchProvider([GOOD_FIX_CODE])
    with pytest.raises(RuntimeError, match="fitted"):
        await run_mcts_tree_search(
            workspace=ws,
            issue_description=ISSUE_TEXT,
            test_command="pytest -q",
            provider=provider_unused,
            sandbox=sandbox,
            tracer=RunTracer(run_id="unfitted"),
            cfg=cfg,
            verifier=unfitted,
        )
    assert provider_unused.planner_calls == 0
    assert sandbox.call_count == 0
    with pytest.raises(RuntimeError, match="fitted"):
        unfitted.score_candidates(ISSUE_TEXT, {}, [])

    # Fitted verifier with empty candidates returns []
    verifier = _fit_real_verifier()
    assert verifier.score_candidates(ISSUE_TEXT, {}, []) == []

    # max_rollouts=0 returns empty failure outcome with 0 sandbox calls
    out_zero, files_zero, diff_zero, nodes_zero = await run_mcts_tree_search(
        workspace=ws,
        issue_description=ISSUE_TEXT,
        test_command="pytest -q",
        provider=_ScriptedPatchProvider([GOOD_FIX_CODE]),
        sandbox=sandbox,
        tracer=RunTracer(run_id="zero_rollouts"),
        cfg=cfg,
        max_rollouts=0,
        verifier=verifier,
    )
    assert out_zero.failure_mode == FailureMode.TEST_FAILURE
    assert files_zero == []
    assert diff_zero == ""
    assert nodes_zero == []
    assert sandbox.call_count == 0

    # top-k=1 strictly refuses to verify rank-2 even if rank-2 would pass
    provider_budget = _ScriptedPatchProvider([GOOD_FIX_CODE, COMMENT_ONLY_CODE, ANTIPATTERN_CODE])
    sb_strict = _RecordingSandbox(passing_substrings=("reviewed divide_safe",))
    out_strict, _, _, nodes_strict = await run_mcts_tree_search(
        workspace=ws,
        issue_description=ISSUE_TEXT,
        test_command="pytest -q",
        provider=provider_budget,
        sandbox=sb_strict,
        tracer=RunTracer(run_id="strict_budget"),
        cfg=cfg,
        max_rollouts=3,
        verifier=verifier,
        sandbox_verify_top_k=1,
    )
    assert out_strict.failure_mode == FailureMode.TEST_FAILURE
    assert sb_strict.call_count == 1
    assert sb_strict.observed_contents[0] == GOOD_FIX_CODE
    assert nodes_strict[0]["rollout"] == 0
    assert nodes_strict[0]["sandbox_verified"] is True
    assert all(not n["sandbox_verified"] for n in nodes_strict[1:])
    # Highest-ranked verified candidate patch is materialized even when tests fail
    assert (ws / "pkg" / "calc.py").read_text(encoding="utf-8") == GOOD_FIX_CODE


@pytest.mark.asyncio
async def test_mcts_verifier_none_with_top_k_caps_rollouts(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    cfg = ForgeSettings(db_path=tmp_path / "none_topk.db", max_repairs=0)
    provider = _ScriptedPatchProvider([COMMENT_ONLY_CODE, GOOD_FIX_CODE, ANTIPATTERN_CODE])
    sandbox = _RecordingSandbox(passing_substrings=("raise ValueError",))

    outcome, _, _, trace_nodes = await run_mcts_tree_search(
        workspace=ws,
        issue_description=ISSUE_TEXT,
        test_command="pytest -q",
        provider=provider,
        sandbox=sandbox,
        tracer=RunTracer(run_id="none_topk"),
        cfg=cfg,
        max_rollouts=3,
        verifier=None,
        sandbox_verify_top_k=1,
    )
    assert outcome.failure_mode == FailureMode.TEST_FAILURE
    assert len(trace_nodes) == 1
    assert trace_nodes[0]["rollout"] == 0

"""Typed domain models for agents, tools, traces, and evaluation benchmarks."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, computed_field


class AgentMode(StrEnum):
    """Execution architecture under evaluation."""

    SINGLE_AGENT = "single_agent"
    MULTI_AGENT = "multi_agent"
    MULTI_AGENT_NO_CRITIC = "multi_agent_no_critic"
    MULTI_AGENT_BM25 = "multi_agent_bm25"
    BEST_OF_N = "best_of_n"
    MCTS_TREE_SEARCH = "mcts_tree_search"


class RetrievalMode(StrEnum):
    """Codebase retrieval strategy."""

    GREP = "grep"
    BM25 = "bm25"
    HYBRID_RRF = "hybrid_rrf"
    NEURAL_RERANK = "neural_rerank"


class FailureMode(StrEnum):
    """Structured failure taxonomy for observability and ablation diagnostics."""

    NONE = "none"
    CONTEXT_MISS = "context_miss"
    SYNTAX_ERROR = "syntax_error"
    TEST_FAILURE = "test_failure"
    TOOL_MISUSE = "tool_misuse"
    GUARDRAIL_BLOCKED = "guardrail_blocked"
    HITL_REJECTED = "hitl_rejected"
    SANDBOX_TIMEOUT = "sandbox_timeout"
    BUDGET_EXCEEDED = "budget_exceeded"
    PROVIDER_ERROR = "provider_error"


class TokenUsage(BaseModel):
    """Token counts tracked across an LLM call or full agent run."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_tokens(self) -> int:
        """Total billed/processed tokens."""
        return self.prompt_tokens + self.completion_tokens

    def add(self, other: TokenUsage) -> TokenUsage:
        """Return a new aggregated TokenUsage."""
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
        )


class ToolCall(BaseModel):
    """Structured tool invocation requested by a model."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    extra_content: dict[str, Any] | None = None


class ToolResult(BaseModel):
    """Result returned by a sandboxed tool execution."""

    tool_call_id: str
    name: str
    success: bool
    output: str
    failure_mode: FailureMode = FailureMode.NONE
    metadata: dict[str, Any] = Field(default_factory=dict)


class LLMMessage(BaseModel):
    """Normalized message across LLM providers."""

    role: str
    content: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class LLMResponse(BaseModel):
    """Normalized LLM response with token usage and timing."""

    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model: str = "unknown"
    latency_ms: float = 0.0
    finish_reason: str = "stop"


class PatchHunk(BaseModel):
    """Search-and-replace or full-content file patch."""

    path: str
    search: str = ""
    replace: str = ""
    full_content: str | None = None


class ApprovalRequest(BaseModel):
    """Human-in-the-loop approval request for risky actions or diffs."""

    request_id: str
    run_id: str
    action_type: str
    summary: str
    reason: str
    diff_preview: str = ""
    risk_score: float = 0.0
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ApprovalDecision(BaseModel):
    """Human operator decision for an ApprovalRequest."""

    request_id: str
    approved: bool
    reviewer: str = "operator"
    comment: str = ""
    decided_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class SpanRecord(BaseModel):
    """Persisted OpenTelemetry span record with LLM and sandbox attributes."""

    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    run_id: str
    name: str
    stage: str
    start_time_ns: int
    end_time_ns: int
    duration_ms: float
    status: str = "OK"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    failure_mode: FailureMode = FailureMode.NONE
    attributes: dict[str, Any] = Field(default_factory=dict)


class BenchmarkTask(BaseModel):
    """Self-contained coding benchmark task with files and verification command."""

    task_id: str
    title: str
    description: str
    difficulty: str = "medium"
    category: str = "bugfix"
    test_command: str = "pytest -q"
    files: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunMetrics(BaseModel):
    """End-to-end execution result and telemetry summary for a single task run."""

    run_id: str
    task_id: str
    mode: AgentMode
    retrieval_mode: RetrievalMode
    model: str
    resolved: bool
    failure_mode: FailureMode = FailureMode.NONE
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    steps: int = 0
    repairs: int = 0
    files_modified: list[str] = Field(default_factory=list)
    diff: str = ""
    final_summary: str = ""
    test_output: str = ""
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AblationArmSummary(BaseModel):
    """Aggregated evaluation metrics for one configuration arm in an ablation study."""

    arm_name: str
    mode: AgentMode
    retrieval_mode: RetrievalMode
    total_tasks: int
    resolved_tasks: int
    pass_rate: float
    mean_cost_usd: float
    cost_per_resolved_usd: float | None = None
    p50_latency_ms: float
    p95_latency_ms: float
    mean_tokens: float
    mean_steps: float
    failure_breakdown: dict[str, int] = Field(default_factory=dict)


class AblationReport(BaseModel):
    """Complete multi-arm ablation benchmark report."""

    report_id: str
    dataset_name: str
    model: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    arms: list[AblationArmSummary] = Field(default_factory=list)
    results: list[RunMetrics] = Field(default_factory=list)

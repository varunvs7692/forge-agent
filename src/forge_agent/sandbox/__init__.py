"""Sandboxed command execution, path/command/AST guardrails, and HITL approvals."""

from forge_agent.sandbox.guardrails import (
    GuardrailViolation,
    PatchAssessment,
    compute_unified_diff,
    inspect_patch_safety,
    resolve_safe_path,
    validate_command,
)
from forge_agent.sandbox.hitl import ApprovalBroker, ApprovalPolicy
from forge_agent.sandbox.runner import (
    DockerSandbox,
    LocalWorktreeSandbox,
    SandboxBackend,
    SandboxExecutionResult,
    SandboxUnavailableError,
    build_sandbox,
)

__all__ = [
    "ApprovalBroker",
    "ApprovalPolicy",
    "DockerSandbox",
    "GuardrailViolation",
    "LocalWorktreeSandbox",
    "PatchAssessment",
    "SandboxBackend",
    "SandboxExecutionResult",
    "SandboxUnavailableError",
    "build_sandbox",
    "compute_unified_diff",
    "inspect_patch_safety",
    "resolve_safe_path",
    "validate_command",
]

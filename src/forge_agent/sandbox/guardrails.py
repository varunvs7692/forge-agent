"""Security guardrails for workspace isolation, command allowlisting, and diff analysis."""

from __future__ import annotations

import ast
import difflib
import re
import shlex
from pathlib import Path

from pydantic import BaseModel

from forge_agent.sandbox.ast_critic import analyze_patch_ast

SENSITIVE_PATH_PATTERNS = (
    ".env",
    ".git/",
    "id_rsa",
    "id_ed25519",
    ".pem",
    ".key",
    "secrets",
    "credentials",
)

DANGEROUS_SHELL_TOKENS = (";", "&&", "||", "|", "`", "$(", ">", "<", "\n", "\r")

ALLOWED_COMMAND_PREFIXES: tuple[tuple[str, ...], ...] = (
    ("pytest",),
    ("python", "-m", "pytest"),
    ("python", "-m", "unittest"),
    ("python", "-m", "py_compile"),
    ("ruff", "check"),
    ("mypy",),
)

SUSPICIOUS_CODE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("shell_injection_risk", re.compile(r"subprocess\.[a-zA-Z_]+\([^)]*shell\s*=\s*True")),
    ("dynamic_exec", re.compile(r"(?<!\.)\b(?:eval|exec)\s*\(")),
    ("os_system", re.compile(r"\bos\.system\s*\(")),
    (
        "hardcoded_secret",
        re.compile(r"(?:sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,})"),
    ),
)


class GuardrailViolation(RuntimeError):
    """Raised when an agent attempts a blocked path, command, or unsafe code change."""


class PatchAssessment(BaseModel):
    """Static safety and blast-radius assessment for a proposed file patch."""

    path: str
    syntax_valid: bool
    syntax_error: str | None = None
    lines_changed: int
    risk_score: float
    risk_reasons: list[str]
    blocked: bool = False
    block_reason: str | None = None
    unified_diff: str = ""


def resolve_safe_path(workspace: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `workspace`, rejecting traversal or secret paths."""
    if not rel_path or rel_path.strip() != rel_path:
        raise GuardrailViolation(f"Invalid empty or padded path: {rel_path!r}")

    normalized = rel_path.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        raise GuardrailViolation(f"Absolute paths are blocked by sandbox guardrail: {rel_path}")

    lower = normalized.lower()
    for pat in SENSITIVE_PATH_PATTERNS:
        if pat in lower or lower.endswith(pat):
            raise GuardrailViolation(f"Access to sensitive path pattern {pat!r} is blocked.")

    root = workspace.resolve()
    target = (root / normalized).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise GuardrailViolation(f"Path traversal outside workspace blocked: {rel_path}") from exc
    return target


def validate_command(command: str) -> list[str]:
    """Validate a test/lint command against strict allowlist and shell-operator rules."""
    if not command or not command.strip():
        raise GuardrailViolation("Empty command is not permitted.")

    for token in DANGEROUS_SHELL_TOKENS:
        if token in command:
            raise GuardrailViolation(f"Shell chaining/redirection token {token!r} is blocked.")

    try:
        argv = shlex.split(command)
    except ValueError as exc:
        raise GuardrailViolation(f"Malformed command syntax: {exc}") from exc

    if not argv:
        raise GuardrailViolation("Empty parsed command.")

    exe = Path(argv[0]).name.lower()
    if exe in {"python3", "python.exe", "py"}:
        argv[0] = "python"
    elif exe == "pytest.exe":
        argv[0] = "pytest"
    else:
        argv[0] = exe

    for prefix in ALLOWED_COMMAND_PREFIXES:
        if tuple(argv[: len(prefix)]) == prefix:
            return argv

    raise GuardrailViolation(
        f"Command {argv[0]!r} is not in sandbox allowlist. "
        "Allowed: pytest, python -m pytest/unittest, ruff check, mypy."
    )


def compute_unified_diff(path: str, old_content: str, new_content: str) -> str:
    """Render a clean unified diff for review and telemetry."""
    old_lines = old_content.splitlines(keepends=True)
    new_lines = new_content.splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
    )


def _count_diff_lines_changed(diff: str) -> int:
    """Count added/removed content lines in a unified diff string."""
    return sum(
        1
        for line in diff.splitlines()
        if (line.startswith("+") or line.startswith("-"))
        and not line.startswith("+++")
        and not line.startswith("---")
    )


def _collect_suspicious_aliases(
    tree: ast.AST,
) -> tuple[set[str], set[str], set[str], set[str], set[str]]:
    """Collect module and function aliases for os, subprocess, and builtins exec helpers."""
    os_mods = {"os"}
    sub_mods = {"subprocess"}
    os_sys_fns: set[str] = set()
    sub_fns: set[str] = set()
    exec_fns = {"eval", "exec"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name
                if alias.name == "os":
                    os_mods.add(bound)
                elif alias.name == "subprocess":
                    sub_mods.add(bound)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            for alias in node.names:
                bound = alias.asname or alias.name
                if node.module == "os" and alias.name == "system":
                    os_sys_fns.add(bound)
                elif node.module == "subprocess" and alias.name in {
                    "run",
                    "Popen",
                    "call",
                    "check_call",
                    "check_output",
                }:
                    sub_fns.add(bound)
                elif node.module == "builtins" and alias.name in {"eval", "exec"}:
                    exec_fns.add(bound)
    return os_mods, sub_mods, os_sys_fns, sub_fns, exec_fns


def _has_shell_true_kw(node: ast.Call) -> bool:
    return any(
        kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True
        for kw in node.keywords
    )


def _record_first_line(lines: dict[str, int], label: str, lineno: int) -> None:
    if lineno >= 1 and (label not in lines or lineno < lines[label]):
        lines[label] = lineno


def _python_ast_suspicious_pattern_lines(tree: ast.AST) -> dict[str, int]:
    """Detect code-execution suspicious calls via AST with earliest 1-based line numbers."""
    os_mods, sub_mods, os_sys_fns, sub_fns, exec_fns = _collect_suspicious_aliases(tree)
    found: dict[str, int] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        lineno = int(getattr(node, "lineno", 0) or 0)
        if isinstance(func, ast.Name):
            if func.id in exec_fns:
                _record_first_line(found, "dynamic_exec", lineno)
            elif func.id in os_sys_fns:
                _record_first_line(found, "os_system", lineno)
            elif func.id in sub_fns and _has_shell_true_kw(node):
                _record_first_line(found, "shell_injection_risk", lineno)
        elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            if func.value.id in os_mods and func.attr == "system":
                _record_first_line(found, "os_system", lineno)
            elif func.value.id in sub_mods and _has_shell_true_kw(node):
                _record_first_line(found, "shell_injection_risk", lineno)
    return found


def find_suspicious_code_pattern_lines(source: str, *, is_python: bool = True) -> dict[str, int]:
    """Return earliest 1-based line numbers for suspicious security pattern labels in `source`."""
    ast_tree: ast.AST | None = None
    if is_python:
        try:
            ast_tree = ast.parse(source)
        except SyntaxError:
            ast_tree = None

    if ast_tree is None:
        regex_hits: dict[str, int] = {}
        for label, pat in SUSPICIOUS_CODE_PATTERNS:
            match = pat.search(source)
            if match is not None:
                regex_hits[label] = source.count("\n", 0, match.start()) + 1
        return regex_hits

    found = _python_ast_suspicious_pattern_lines(ast_tree)
    for label, pat in SUSPICIOUS_CODE_PATTERNS:
        if label == "hardcoded_secret":
            match = pat.search(source)
            if match is not None:
                _record_first_line(found, label, source.count("\n", 0, match.start()) + 1)
    return found


def find_suspicious_code_patterns(source: str, *, is_python: bool = True) -> set[str]:
    """Return suspicious security pattern labels present in `source`.

    For valid Python files, code-execution rules (`dynamic_exec`, `os_system`,
    `shell_injection_risk`) are checked via AST calls so docstrings, comments,
    and plain strings do not trigger false positives. `hardcoded_secret` is
    always scanned against raw text. Non-Python or unparseable files fall back
    to regex matching across all rules.
    """
    return set(find_suspicious_code_pattern_lines(source, is_python=is_python))


def _scan_suspicious_patterns(
    old_content: str,
    new_content: str,
    *,
    is_python: bool = True,
) -> tuple[list[str], float, bool, str | None]:
    """Return newly introduced suspicious pattern labels, max risk, and optional block."""
    old_hits = find_suspicious_code_patterns(old_content, is_python=is_python)
    new_hits = find_suspicious_code_patterns(new_content, is_python=is_python)
    labels: list[str] = []
    risk = 0.0
    blocked = False
    block_reason: str | None = None
    for label, _ in SUSPICIOUS_CODE_PATTERNS:
        if label in new_hits and label not in old_hits:
            labels.append(label)
            risk = max(risk, 0.9)
            if label == "hardcoded_secret":
                blocked = True
                block_reason = "Hardcoded secret pattern detected in patch."
    return labels, risk, blocked, block_reason


def inspect_patch_safety(
    path: str,
    old_content: str,
    new_content: str,
    allow_test_edits: bool = False,
) -> PatchAssessment:
    """Analyze syntax, suspicious patterns, and blast radius of a candidate patch."""
    diff = compute_unified_diff(path, old_content, new_content)
    lines_changed = _count_diff_lines_changed(diff)

    reasons: list[str] = []
    risk = min(0.5, lines_changed / 120.0)
    blocked = False
    block_reason: str | None = None

    if not allow_test_edits and (Path(path).name.startswith("test_") or "/tests/" in f"/{path}"):
        blocked = True
        block_reason = "Modifying existing test files is blocked to prevent reward hacking."
        reasons.append("test_file_modification")
        risk = 1.0

    syntax_valid = True
    syntax_error: str | None = None
    if path.endswith(".py"):
        try:
            ast.parse(new_content)
        except SyntaxError as exc:
            syntax_valid = False
            syntax_error = f"Line {exc.lineno}: {exc.msg}"
            reasons.append("python_syntax_error")
            risk = max(risk, 0.85)

    pat_labels, pat_risk, pat_blocked, pat_block_reason = _scan_suspicious_patterns(
        old_content, new_content, is_python=path.endswith(".py")
    )
    reasons.extend(pat_labels)
    risk = max(risk, pat_risk)
    if pat_blocked:
        blocked = True
        block_reason = pat_block_reason

    if lines_changed > 40:
        reasons.append("large_blast_radius")
        risk = max(risk, 0.65)

    if path.endswith(".py") and syntax_valid:
        ast_report = analyze_patch_ast(old_content, new_content)
        for issue in ast_report.issues:
            reasons.append(issue)
            risk = max(risk, 0.6)

    return PatchAssessment(
        path=path,
        syntax_valid=syntax_valid,
        syntax_error=syntax_error,
        lines_changed=lines_changed,
        risk_score=round(min(1.0, risk), 3),
        risk_reasons=reasons,
        blocked=blocked,
        block_reason=block_reason,
        unified_diff=diff,
    )


_PII_REDACT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("TOKEN", re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
)


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Redact emails, API keys, and JWT secrets from logs or prompts."""
    hits: list[str] = []
    cleaned = text
    for label, pat in _PII_REDACT_PATTERNS:
        if pat.search(cleaned):
            hits.append(label)
            cleaned = pat.sub(f"[REDACTED_{label}]", cleaned)
    return cleaned, hits

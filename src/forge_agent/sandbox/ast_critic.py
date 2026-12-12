"""Static AST code quality, cyclomatic complexity delta, and anti-pattern analyzer."""

from __future__ import annotations

import ast

from pydantic import BaseModel, Field


class AstQualityReport(BaseModel):
    """Static complexity and Python anti-pattern signals comparing old vs new code."""

    complexity_before: int
    complexity_after: int
    complexity_delta: int
    issues: list[str] = Field(default_factory=list)


def _node_branch_complexity(node: ast.AST) -> int:
    score = 1
    for child in ast.walk(node):
        if isinstance(
            child,
            (
                ast.If,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.With,
                ast.AsyncWith,
                ast.ExceptHandler,
                ast.IfExp,
                ast.comprehension,
            ),
        ):
            score += 1
        elif isinstance(child, ast.BoolOp):
            score += max(1, len(child.values) - 1)
    return score


def cyclomatic_complexity(source: str) -> int:
    """Estimate total McCabe branch complexity across all AST decision nodes."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return 0
    return _node_branch_complexity(tree)


def max_function_complexity(source: str) -> tuple[str, int]:
    """Return `(func_name, mccabe_score)` for the highest-complexity function in `source`."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ("", 0)
    worst_name = ""
    worst_score = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            score = _node_branch_complexity(node)
            if score > worst_score:
                worst_score = score
                worst_name = node.name
    return (worst_name, worst_score)


def detect_ast_antipatterns(source: str) -> list[str]:
    """Detect bare excepts and mutable default arguments via AST inspection."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    issues: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            issues.append("bare_except_clause")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for default in node.args.defaults:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    issues.append("mutable_default_arg")
    return sorted(set(issues))


def analyze_patch_ast(old_source: str, new_source: str) -> AstQualityReport:
    """Compare complexity and anti-patterns introduced by a patch."""
    c_old = cyclomatic_complexity(old_source)
    c_new = cyclomatic_complexity(new_source)
    old_issues = set(detect_ast_antipatterns(old_source))
    new_issues = set(detect_ast_antipatterns(new_source)) - old_issues
    delta = c_new - c_old
    issues = sorted(new_issues)
    if delta >= 8:
        issues.append("complexity_spike")
    return AstQualityReport(
        complexity_before=c_old,
        complexity_after=c_new,
        complexity_delta=delta,
        issues=issues,
    )

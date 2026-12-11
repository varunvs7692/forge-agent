"""AST Call-Graph builder and 2-hop impact-radius analyzer across Python repositories."""

from __future__ import annotations

import ast
from collections import defaultdict, deque
from pathlib import Path

from pydantic import BaseModel, Field

from forge_agent.retrieval.ast_map import IGNORED_DIRS


class SymbolNode(BaseModel):
    """Defined function or method with outgoing call names."""

    qualname: str
    file_path: str
    name: str
    start_line: int
    calls: list[str] = Field(default_factory=list)


class ImpactReport(BaseModel):
    """2-hop upstream caller and file blast-radius analysis for a target symbol."""

    target_symbol: str
    defined_in: list[str] = Field(default_factory=list)
    direct_callers: list[str] = Field(default_factory=list)
    transitive_callers: list[str] = Field(default_factory=list)
    affected_files: list[str] = Field(default_factory=list)


def _callee_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


class _FunctionCallVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.calls: list[str] = []

    def visit_Call(self, node: ast.Call) -> None:
        name = _callee_name(node.func)
        if name:
            self.calls.append(name)
        self.generic_visit(node)


class CallGraph:
    """Repository-wide AST call graph supporting reverse caller impact analysis."""

    def __init__(self, nodes: dict[str, SymbolNode], reverse_edges: dict[str, set[str]]) -> None:
        self.nodes = nodes
        self.reverse_edges = reverse_edges

    @classmethod
    def from_workspace(cls, workspace: Path) -> CallGraph:
        """Parse all Python source files in `workspace` into an AST call graph."""
        nodes: dict[str, SymbolNode] = {}
        name_to_quals: dict[str, list[str]] = defaultdict(list)

        for path in sorted(workspace.rglob("*.py")):
            if any(part in IGNORED_DIRS for part in path.parts):
                continue
            rel = path.relative_to(workspace).as_posix()
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, SyntaxError):
                continue

            for stmt in tree.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    visitor = _FunctionCallVisitor()
                    visitor.visit(stmt)
                    qual = f"{rel}::{stmt.name}"
                    nodes[qual] = SymbolNode(
                        qualname=qual,
                        file_path=rel,
                        name=stmt.name,
                        start_line=stmt.lineno,
                        calls=sorted(set(visitor.calls)),
                    )
                    name_to_quals[stmt.name].append(qual)
                elif isinstance(stmt, ast.ClassDef):
                    for item in stmt.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            visitor = _FunctionCallVisitor()
                            visitor.visit(item)
                            sym = f"{stmt.name}.{item.name}"
                            qual = f"{rel}::{sym}"
                            nodes[qual] = SymbolNode(
                                qualname=qual,
                                file_path=rel,
                                name=item.name,
                                start_line=item.lineno,
                                calls=sorted(set(visitor.calls)),
                            )
                            name_to_quals[item.name].append(qual)

        reverse_edges: dict[str, set[str]] = defaultdict(set)
        for caller_qual, node in nodes.items():
            for callee_short in node.calls:
                for target_qual in name_to_quals.get(callee_short, []):
                    if target_qual != caller_qual:
                        reverse_edges[target_qual].add(caller_qual)

        return cls(nodes=nodes, reverse_edges=reverse_edges)

    def impact_radius(self, symbol_name: str, max_hops: int = 2) -> ImpactReport:
        """Compute direct and transitive upstream callers for `symbol_name`."""
        seeds = [
            qual
            for qual, node in self.nodes.items()
            if node.name == symbol_name or qual.endswith(f"::{symbol_name}")
        ]
        direct: set[str] = set()
        transitive: set[str] = set()
        visited = set(seeds)
        q: deque[tuple[str, int]] = deque((s, 0) for s in seeds)

        while q:
            cur, depth = q.popleft()
            if depth >= max_hops:
                continue
            for caller in sorted(self.reverse_edges.get(cur, set())):
                if depth == 0:
                    direct.add(caller)
                if caller not in visited:
                    visited.add(caller)
                    transitive.add(caller)
                    q.append((caller, depth + 1))

        affected_files = sorted(
            {self.nodes[q].file_path for q in (*seeds, *transitive) if q in self.nodes}
        )
        return ImpactReport(
            target_symbol=symbol_name,
            defined_in=sorted(self.nodes[s].file_path for s in seeds),
            direct_callers=sorted(direct),
            transitive_callers=sorted(transitive),
            affected_files=affected_files,
        )

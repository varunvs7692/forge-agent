"""AST-based Python repository symbol extractor and import dependency mapper."""

from __future__ import annotations

import ast
import os
from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel, Field

IGNORED_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "node_modules",
    "dist",
    "build",
}


class SymbolInfo(BaseModel):
    """Extracted class or function definition."""

    name: str
    kind: str  # "class" | "function" | "async_function" | "method"
    start_line: int
    end_line: int
    signature: str
    docstring: str = ""


class FileSymbols(BaseModel):
    """AST summary for a single source file."""

    path: str
    imports: list[str] = Field(default_factory=list)
    symbols: list[SymbolInfo] = Field(default_factory=list)
    lines: int = 0


class RepoMap(BaseModel):
    """Structured map of repository files, symbols, and internal import edges."""

    files: dict[str, FileSymbols] = Field(default_factory=dict)
    reverse_deps: dict[str, list[str]] = Field(default_factory=dict)

    def render_summary(self, max_files: int = 25) -> str:
        """Render a compact LLM-friendly repo map showing files and symbol signatures."""
        ordered = sorted(
            self.files.values(),
            key=lambda f: (-len(self.reverse_deps.get(f.path, [])), f.path),
        )[:max_files]
        lines: list[str] = []
        for fs in ordered:
            in_deg = len(self.reverse_deps.get(fs.path, []))
            header = f"{fs.path} ({fs.lines} lines, imported_by={in_deg})"
            lines.append(header)
            for sym in fs.symbols[:12]:
                lines.append(
                    f"  - [{sym.kind}] {sym.signature} (L{sym.start_line}-L{sym.end_line})"
                )
        return "\n".join(lines)


def _format_args(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = [arg.arg for arg in node.args.posonlyargs]
    args.extend(arg.arg for arg in node.args.args)
    if node.args.vararg:
        args.append(f"*{node.args.vararg.arg}")
    args.extend(arg.arg for arg in node.args.kwonlyargs)
    if node.args.kwarg:
        args.append(f"**{node.args.kwarg.arg}")
    return ", ".join(args)


def _symbol_from_function(
    node: ast.FunctionDef | ast.AsyncFunctionDef, *, class_name: str | None = None
) -> SymbolInfo:
    is_async = isinstance(node, ast.AsyncFunctionDef)
    prefix = "async def " if is_async else "def "
    if class_name:
        name = f"{class_name}.{node.name}"
        kind = "method"
        doc_limit = 120
    else:
        name = node.name
        kind = "async_function" if is_async else "function"
        doc_limit = 160
    return SymbolInfo(
        name=name,
        kind=kind,
        start_line=node.lineno,
        end_line=node.end_lineno or node.lineno,
        signature=f"{prefix}{name}({_format_args(node)})",
        docstring=(ast.get_docstring(node) or "")[:doc_limit],
    )


def _symbols_from_class(node: ast.ClassDef) -> list[SymbolInfo]:
    bases = [ast.unparse(b) for b in node.bases] if node.bases else []
    sig = f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}"
    out = [
        SymbolInfo(
            name=node.name,
            kind="class",
            start_line=node.lineno,
            end_line=node.end_lineno or node.lineno,
            signature=sig,
            docstring=(ast.get_docstring(node) or "")[:160],
        )
    ]
    for item in node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(_symbol_from_function(item, class_name=node.name))
    return out


def parse_python_file(rel_path: str, source: str) -> FileSymbols:
    """Parse a Python source file into symbols and import targets."""
    lines = source.count("\n") + (1 if source else 0)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return FileSymbols(path=rel_path, lines=lines)

    imports: list[str] = []
    symbols: list[SymbolInfo] = []

    for node in tree.body:
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
        elif isinstance(node, ast.ClassDef):
            symbols.extend(_symbols_from_class(node))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols.append(_symbol_from_function(node))

    return FileSymbols(path=rel_path, imports=imports, symbols=symbols, lines=lines)


def _module_candidates(rel_path: str) -> set[str]:
    stem = rel_path[:-3] if rel_path.endswith(".py") else rel_path
    parts = [p for p in stem.replace("\\", "/").split("/") if p]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    candidates: set[str] = set()
    for idx in range(len(parts)):
        candidates.add(".".join(parts[idx:]))
    return candidates


def iter_repo_files(workspace: Path, suffixes: set[str] | None = None) -> list[Path]:
    """Walk `workspace` pruning ignored/dot/egg-info directories in-place before descending."""
    collected: list[Path] = []
    root_path = workspace.resolve()
    for dirpath, dirnames, filenames in os.walk(root_path):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in IGNORED_DIRS and not d.startswith(".") and not d.endswith(".egg-info")
        )
        base = Path(dirpath)
        for name in sorted(filenames):
            if suffixes is not None and Path(name).suffix.lower() not in suffixes:
                continue
            collected.append(base / name)
    return collected


def build_repo_map(workspace: Path) -> RepoMap:
    """Scan Python files in a workspace and build symbols + reverse dependency graph."""
    ws = workspace.resolve()
    files: dict[str, FileSymbols] = {}
    module_to_path: dict[str, str] = {}

    for path in iter_repo_files(ws, {".py"}):
        rel_path = path.relative_to(ws).as_posix()
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        fs = parse_python_file(rel_path, content)
        files[rel_path] = fs
        for mod in _module_candidates(rel_path):
            module_to_path[mod] = rel_path

    reverse_deps: dict[str, list[str]] = defaultdict(list)
    for rel_path, fs in files.items():
        for imp in fs.imports:
            target = module_to_path.get(imp)
            if target and target != rel_path and rel_path not in reverse_deps[target]:
                reverse_deps[target].append(rel_path)

    return RepoMap(files=files, reverse_deps=dict(reverse_deps))

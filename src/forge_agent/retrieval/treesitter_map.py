"""Polyglot Tree-sitter CST/AST parser + PageRank RepoMap (Python/JS/TS/Go/Rust/Java)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx
import tree_sitter_go as tsgo
import tree_sitter_java as tsjava
import tree_sitter_javascript as tsjs
import tree_sitter_python as tspython
import tree_sitter_rust as tsrust
import tree_sitter_typescript as tsts
from tree_sitter import Language, Node, Parser

from forge_agent.retrieval.ast_map import iter_repo_files

_PY_LANG = Language(tspython.language())
_JS_LANG = Language(tsjs.language())
_TS_LANG = Language(tsts.language_typescript())
_TSX_LANG = Language(tsts.language_tsx())
_GO_LANG = Language(tsgo.language())
_RUST_LANG = Language(tsrust.language())
_JAVA_LANG = Language(tsjava.language())

_LANG_BY_SUFFIX: dict[str, tuple[str, Language]] = {
    ".py": ("python", _PY_LANG),
    ".js": ("javascript", _JS_LANG),
    ".jsx": ("javascript", _JS_LANG),
    ".ts": ("typescript", _TS_LANG),
    ".tsx": ("tsx", _TSX_LANG),
    ".go": ("go", _GO_LANG),
    ".rs": ("rust", _RUST_LANG),
    ".java": ("java", _JAVA_LANG),
}

_DEF_NODE_TYPES = {
    "function_definition",
    "async_function_definition",
    "class_definition",
    "function_declaration",
    "class_declaration",
    "method_definition",
    "interface_declaration",
    "type_alias_declaration",
    "lexical_declaration",
    # Go
    "method_declaration",
    "type_spec",
    # Rust
    "function_item",
    "struct_item",
    "enum_item",
    "trait_item",
    "type_item",
    "mod_item",
    # Java (shares class_declaration, interface_declaration, method_declaration)
    "enum_declaration",
    "record_declaration",
    "constructor_declaration",
}

_IDENT_NODE_TYPES = {
    "identifier",
    "property_identifier",
    "type_identifier",
    "field_identifier",
}


@dataclass(frozen=True)
class PolyglotSymbol:
    """Symbol definition parsed via Tree-sitter across Python/JS/TS/Go/Rust/Java files."""

    name: str
    kind: str
    language: str
    path: str
    start_line: int


@dataclass
class PolyglotRepoMap:
    """Multi-language symbol index + NetworkX PageRank file/symbol centrality."""

    symbols_by_file: dict[str, list[PolyglotSymbol]] = field(default_factory=dict)
    pagerank_scores: dict[str, float] = field(default_factory=dict)
    edges: list[tuple[str, str, int]] = field(default_factory=list)
    languages_detected: list[str] = field(default_factory=list)


def _walk_nodes(root: Node) -> list[Node]:
    out: list[Node] = []
    stack = [root]
    while stack:
        cur = stack.pop()
        out.append(cur)
        stack.extend(reversed(cur.children))
    return out


def _extract_name(node: Node, src: bytes) -> str:
    name_child = node.child_by_field_name("name")
    if name_child is not None:
        return src[name_child.start_byte : name_child.end_byte].decode("utf-8", errors="ignore")
    for ch in node.children:
        if ch.type in _IDENT_NODE_TYPES:
            return src[ch.start_byte : ch.end_byte].decode("utf-8", errors="ignore")
        if ch.type == "variable_declarator":
            inner = ch.child_by_field_name("name")
            if inner is not None:
                return src[inner.start_byte : inner.end_byte].decode("utf-8", errors="ignore")
    return ""


def _extract_file_symbols(
    parser: Parser,
    raw: bytes,
    lang_name: str,
    rel: str,
    symbol_owners: dict[str, set[str]],
) -> tuple[list[PolyglotSymbol], list[str]]:
    tree = parser.parse(raw)
    syms: list[PolyglotSymbol] = []
    idents: list[str] = []

    for node in _walk_nodes(tree.root_node):
        if node.type in _DEF_NODE_TYPES:
            sym_name = _extract_name(node, raw)
            if sym_name and len(sym_name) >= 2:
                syms.append(
                    PolyglotSymbol(
                        name=sym_name,
                        kind=node.type,
                        language=lang_name,
                        path=rel,
                        start_line=int(node.start_point[0]) + 1,
                    )
                )
                symbol_owners.setdefault(sym_name, set()).add(rel)
        elif node.type in _IDENT_NODE_TYPES:
            ident = raw[node.start_byte : node.end_byte].decode("utf-8", errors="ignore")
            if len(ident) >= 2:
                idents.append(ident)
    return syms, idents


def _build_dependency_edges(
    file_identifiers: dict[str, list[str]],
    symbol_owners: dict[str, set[str]],
) -> list[tuple[str, str, int]]:
    edge_weights: dict[tuple[str, str], int] = {}
    for src_file, idents in file_identifiers.items():
        for ident in idents:
            for dst_file in symbol_owners.get(ident, set()):
                if dst_file != src_file:
                    key = (src_file, dst_file)
                    edge_weights[key] = edge_weights.get(key, 0) + 1
    return [(u, v, w) for (u, v), w in edge_weights.items()]


def build_polyglot_pagerank_map(workspace: Path) -> PolyglotRepoMap:
    """Parse Python, JS, TS/TSX, Go, Rust, and Java files via Tree-sitter and rank with PageRank."""
    ws = workspace.resolve()
    parsers: dict[str, Parser] = {
        lang_name: Parser(lang) for lang_name, lang in set(_LANG_BY_SUFFIX.values())
    }
    symbols_by_file: dict[str, list[PolyglotSymbol]] = {}
    symbol_owners: dict[str, set[str]] = {}
    file_identifiers: dict[str, list[str]] = {}
    langs_seen: set[str] = set()

    for path in iter_repo_files(ws, set(_LANG_BY_SUFFIX.keys())):
        spec = _LANG_BY_SUFFIX.get(path.suffix.lower())
        if spec is None:
            continue
        lang_name, _ = spec
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        rel = path.relative_to(ws).as_posix()
        langs_seen.add(lang_name)
        syms, idents = _extract_file_symbols(parsers[lang_name], raw, lang_name, rel, symbol_owners)
        symbols_by_file[rel] = syms
        file_identifiers[rel] = idents

    graph: Any = nx.DiGraph()
    for fpath in symbols_by_file:
        graph.add_node(fpath)

    edges = _build_dependency_edges(file_identifiers, symbol_owners)
    for u, v, w in edges:
        graph.add_edge(u, v, weight=float(w))

    pagerank: dict[str, float] = {}
    if graph.number_of_nodes() > 0:
        pr_raw = nx.pagerank(graph, alpha=0.85, weight="weight")
        pagerank = {str(k): round(float(v), 6) for k, v in pr_raw.items()}

    return PolyglotRepoMap(
        symbols_by_file=symbols_by_file,
        pagerank_scores=pagerank,
        edges=sorted(edges),
        languages_detected=sorted(langs_seen),
    )

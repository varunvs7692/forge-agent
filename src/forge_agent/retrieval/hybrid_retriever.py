"""Code-aware hybrid retriever combining Okapi BM25, SVD dense vectors, RRF, and AST signals."""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from forge_agent.core.models import RetrievalMode
from forge_agent.retrieval.ast_map import RepoMap, build_repo_map, iter_repo_files
from forge_agent.retrieval.treesitter_map import PolyglotRepoMap, build_polyglot_pagerank_map

_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


@lru_cache(maxsize=2)
def _load_code_neural_models() -> tuple[Any, Any, Any, Any]:
    import os

    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    bi_tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
    bi_mod: Any = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5")
    bi_mod.eval()
    ce_tok = AutoTokenizer.from_pretrained("cross-encoder/ms-marco-MiniLM-L-6-v2")
    ce_mod: Any = AutoModelForSequenceClassification.from_pretrained(
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    ce_mod.eval()
    return bi_tok, bi_mod, ce_tok, ce_mod


def tokenize_code(text: str) -> list[str]:
    """Split identifiers on camelCase, snake_case, and punctuation into lowercase tokens."""
    expanded = _CAMEL_RE.sub(r"\1 \2", text)
    raw_tokens = _TOKEN_RE.findall(expanded)
    tokens: list[str] = []
    for tok in raw_tokens:
        lower = tok.lower()
        parts = [p for p in lower.split("_") if p]
        if len(parts) > 1:
            tokens.append(lower)
            tokens.extend(parts)
        elif parts:
            tokens.append(parts[0])
    return tokens


class RetrievalResult(BaseModel):
    """Ranked repository file hit with component scores for observability."""

    path: str
    score: float
    bm25_score: float = 0.0
    dense_score: float = 0.0
    ast_bonus: float = 0.0
    matched_symbols: list[str] = Field(default_factory=list)
    content: str = ""


class _IndexedDoc:
    def __init__(self, path: str, content: str, tokens: list[str]) -> None:
        self.path = path
        self.content = content
        self.tokens = tokens
        self.tf = Counter(tokens)


class HybridCodeRetriever:
    """Indexes repository files and supports grep, BM25, and Hybrid RRF+AST retrieval."""

    def __init__(self, workspace: Path, repo_map: RepoMap | None = None) -> None:
        self.workspace = workspace.resolve()
        self.repo_map = repo_map or build_repo_map(self.workspace)
        self.polyglot_map: PolyglotRepoMap = build_polyglot_pagerank_map(self.workspace)
        self.docs: list[_IndexedDoc] = []
        self._doc_freq: Counter[str] = Counter()
        self._avgdl: float = 1.0
        self._dense_matrix: np.ndarray | None = None
        self._vectorizer: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._build_index()

    def _build_index(self) -> None:
        allowed_suffixes = {
            ".py",
            ".js",
            ".jsx",
            ".ts",
            ".tsx",
            ".go",
            ".rs",
            ".java",
            ".md",
            ".toml",
            ".yaml",
            ".yml",
            ".json",
            ".sql",
        }
        for path in iter_repo_files(self.workspace, allowed_suffixes):
            rel = path.relative_to(self.workspace).as_posix()
            try:
                content = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            symbol_text = ""
            if rel in self.repo_map.files:
                symbol_text = " ".join(s.signature for s in self.repo_map.files[rel].symbols)
            elif rel in self.polyglot_map.symbols_by_file:
                symbol_text = " ".join(s.name for s in self.polyglot_map.symbols_by_file[rel])
            tokens = tokenize_code(f"{rel} {symbol_text}\n{content}")
            doc = _IndexedDoc(path=rel, content=content, tokens=tokens)
            self.docs.append(doc)
            for term in set(tokens):
                self._doc_freq[term] += 1

        if not self.docs:
            return
        self._avgdl = sum(len(d.tokens) for d in self.docs) / len(self.docs)

        # Build dense semantic projection using TF-IDF + SVD (or normalized TF-IDF when tiny)
        corpus = [" ".join(d.tokens) if d.tokens else "empty" for d in self.docs]
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=4096)
        tfidf = self._vectorizer.fit_transform(corpus)
        n_docs, n_features = tfidf.shape
        if n_docs >= 8 and n_features >= 12:
            n_comp = min(64, n_docs - 1, n_features - 1)
            self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
            dense = self._svd.fit_transform(tfidf)
        else:
            self._svd = None
            dense = tfidf.toarray()
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        self._dense_matrix = dense / norms

    def _bm25_scores(
        self, query_tokens: list[str], k1: float = 1.5, b: float = 0.75
    ) -> list[float]:
        n_docs = len(self.docs)
        if n_docs == 0:
            return []
        scores: list[float] = []
        for doc in self.docs:
            score = 0.0
            dl = max(1, len(doc.tokens))
            for term in query_tokens:
                df = self._doc_freq.get(term, 0)
                if df == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                tf = doc.tf.get(term, 0)
                if tf > 0:
                    denom = tf + k1 * (1.0 - b + b * (dl / self._avgdl))
                    score += idf * ((tf * (k1 + 1.0)) / denom)
            scores.append(score)
        return scores

    def _dense_scores(self, query_tokens: list[str]) -> list[float]:
        if self._dense_matrix is None or self._vectorizer is None:
            return [0.0] * len(self.docs)
        q_text = " ".join(query_tokens) if query_tokens else "empty"
        q_tfidf = self._vectorizer.transform([q_text])
        q_vec = self._svd.transform(q_tfidf) if self._svd is not None else q_tfidf.toarray()
        norm = float(np.linalg.norm(q_vec))
        if norm > 0.0:
            q_vec = q_vec / norm
        sims = (self._dense_matrix @ q_vec.T).reshape(-1)
        return [float(x) for x in sims]

    def _grep_scores(self, query: str, query_tokens: list[str]) -> list[float]:
        raw_terms = [t.lower() for t in _TOKEN_RE.findall(query) if len(t) >= 3]
        terms = raw_terms or query_tokens
        scores: list[float] = []
        for doc in self.docs:
            haystack = f"{doc.path}\n{doc.content}".lower()
            hits = sum(haystack.count(term) for term in set(terms))
            scores.append(float(hits))
        return scores

    def _compute_ast_bonus(
        self, doc_path: str, query_token_set: set[str]
    ) -> tuple[float, list[str]]:
        matched_syms: list[str] = []
        ast_bonus = 0.0
        fs = self.repo_map.files.get(doc_path)
        if fs is not None:
            for sym in fs.symbols:
                if set(tokenize_code(sym.name)) & query_token_set:
                    matched_syms.append(sym.name)
            in_degree = len(self.repo_map.reverse_deps.get(doc_path, []))
            ast_bonus = min(0.0006, 0.00018 * len(matched_syms) + 0.00004 * in_degree)
        elif doc_path in self.polyglot_map.symbols_by_file:
            for ps in self.polyglot_map.symbols_by_file[doc_path]:
                if set(tokenize_code(ps.name)) & query_token_set:
                    matched_syms.append(ps.name)
            pr = self.polyglot_map.pagerank_scores.get(doc_path, 0.0)
            ast_bonus = min(0.0006, 0.00018 * len(matched_syms) + 0.001 * pr)

        if Path(doc_path).name.startswith("test_"):
            ast_bonus -= 0.0005
        return ast_bonus, matched_syms

    def _score_hybrid_candidates(
        self,
        candidate_indices: list[int],
        bm25: list[float],
        dense: list[float],
        query_tokens: list[str],
    ) -> list[tuple[float, int, float, list[str]]]:
        bm25_order = sorted(candidate_indices, key=lambda i: (-bm25[i], self.docs[i].path))
        dense_order = sorted(candidate_indices, key=lambda i: (-dense[i], self.docs[i].path))
        bm25_rank = {doc_idx: rank + 1 for rank, doc_idx in enumerate(bm25_order)}
        dense_rank = {doc_idx: rank + 1 for rank, doc_idx in enumerate(dense_order)}

        rrf_k = 60.0
        query_token_set = set(query_tokens)
        scored: list[tuple[float, int, float, list[str]]] = []
        for idx in candidate_indices:
            doc = self.docs[idx]
            rrf = (1.0 / (rrf_k + bm25_rank[idx])) + (1.0 / (rrf_k + dense_rank[idx]))
            ast_bonus, matched_syms = self._compute_ast_bonus(doc.path, query_token_set)
            scored.append((rrf + ast_bonus, idx, ast_bonus, matched_syms))
        scored.sort(key=lambda item: (-item[0], self.docs[item[1]].path))
        return scored

    def _neural_rerank(
        self,
        query: str,
        scored: list[tuple[float, int, float, list[str]]],
        bm25: list[float],
        top_k: int,
    ) -> list[RetrievalResult]:
        import torch

        bi_tok, bi_mod, ce_tok, ce_mod = _load_code_neural_models()
        pool = scored[: max(top_k * 2, 6)]
        texts = [f"{self.docs[i].path}\n{self.docs[i].content[:500]}" for _, i, _, _ in pool]
        with torch.inference_mode():
            q_enc = bi_tok([query], return_tensors="pt", truncation=True, max_length=256)
            d_enc = bi_tok(
                texts, return_tensors="pt", padding=True, truncation=True, max_length=256
            )
            q_emb = torch.nn.functional.normalize(
                bi_mod(**q_enc).last_hidden_state[:, 0], dim=-1
            )
            d_emb = torch.nn.functional.normalize(
                bi_mod(**d_enc).last_hidden_state[:, 0], dim=-1
            )
            bi_sims = (d_emb @ q_emb.T).squeeze(-1).tolist()

            ce_inp = ce_tok(
                [query] * len(texts),
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            )
            ce_logits = ce_mod(**ce_inp).logits.squeeze(-1).tolist()
            if isinstance(ce_logits, float):
                ce_logits = [ce_logits]
            if isinstance(bi_sims, float):
                bi_sims = [bi_sims]

        reranked = [
            (
                rrf_sc + 0.015 * float(ce_logits[k_idx]) + 0.01 * float(bi_sims[k_idx]),
                doc_i,
                ast_b,
                syms,
                float(bi_sims[k_idx]),
            )
            for k_idx, (rrf_sc, doc_i, ast_b, syms) in enumerate(pool)
        ]
        reranked.sort(key=lambda item: (-item[0], self.docs[item[1]].path))
        return [
            RetrievalResult(
                path=self.docs[idx].path,
                score=round(tot, 5),
                bm25_score=round(bm25[idx], 4),
                dense_score=round(bge_s, 4),
                ast_bonus=round(ast_b, 5),
                matched_symbols=syms[:8],
                content=self.docs[idx].content,
            )
            for tot, idx, ast_b, syms, bge_s in reranked[:top_k]
        ]

    def _rank_single_signal(
        self,
        candidate_indices: list[int],
        scores: list[float],
        top_k: int,
        include_bm25: bool = False,
    ) -> list[RetrievalResult]:
        ranked = sorted(candidate_indices, key=lambda i: (-scores[i], self.docs[i].path))
        return [
            RetrievalResult(
                path=self.docs[i].path,
                score=round(scores[i], 4),
                bm25_score=round(scores[i], 4) if include_bm25 else 0.0,
                content=self.docs[i].content,
            )
            for i in ranked[:top_k]
        ]

    def search(
        self,
        query: str,
        mode: RetrievalMode = RetrievalMode.HYBRID_RRF,
        top_k: int = 5,
        include_tests: bool = True,
    ) -> list[RetrievalResult]:
        """Rank repository files using the chosen retrieval mode."""
        if not self.docs:
            return []

        query_tokens = tokenize_code(query)
        candidate_indices = [
            i
            for i, doc in enumerate(self.docs)
            if include_tests or not Path(doc.path).name.startswith("test_")
        ] or list(range(len(self.docs)))

        if mode == RetrievalMode.GREP:
            grep = self._grep_scores(query, query_tokens)
            return self._rank_single_signal(candidate_indices, grep, top_k)

        bm25 = self._bm25_scores(query_tokens)
        if mode == RetrievalMode.BM25:
            return self._rank_single_signal(candidate_indices, bm25, top_k, include_bm25=True)

        dense = self._dense_scores(query_tokens)
        scored = self._score_hybrid_candidates(candidate_indices, bm25, dense, query_tokens)
        if mode == RetrievalMode.NEURAL_RERANK and scored:
            return self._neural_rerank(query, scored, bm25, top_k)

        return [
            RetrievalResult(
                path=self.docs[idx].path,
                score=round(total, 5),
                bm25_score=round(bm25[idx], 4),
                dense_score=round(dense[idx], 4),
                ast_bonus=round(ast_bonus, 5),
                matched_symbols=syms[:8],
                content=self.docs[idx].content,
            )
            for total, idx, ast_bonus, syms in scored[:top_k]
        ]

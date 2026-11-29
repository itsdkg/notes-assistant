"""Hybrid retrieval: BM25 (SQLite FTS5) + vector cosine, fused with RRF, then reranked."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .llm import ChatModel, Embedder
from .store import ChunkRow, Store

Mode = Literal["bm25", "vector", "hybrid"]
Rerank = Literal["none", "features", "llm"]

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "about",
        "into",
        "any",
        "all",
    ]
)
TOKEN_RE = re.compile(r"[a-z0-9']+")


def terms(text: str) -> set[str]:
    return {t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1}


def _stem(word: str) -> str:
    for suffix in ("ing", "ies", "es", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


@dataclass
class Hit:
    chunk: ChunkRow
    score: float
    signals: dict[str, float] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        return f"{self.chunk.path}#{self.chunk.anchor}" if self.chunk.anchor else self.chunk.path


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion: sum of 1 / (k + rank) over every ranking a doc appears in."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + rank)
    return fused


def feature_score(query: str, chunk: ChunkRow, cosine: float) -> float:
    """A cheap, explainable reranker: semantic similarity + how well the words line up."""
    q = {_stem(t) for t in terms(query)}
    if not q:
        return cosine
    body = {_stem(t) for t in terms(chunk.text)}
    head = {_stem(t) for t in terms(f"{chunk.title} {chunk.heading} {' '.join(chunk.tags)}")}
    coverage = len(q & (body | head)) / len(q)
    head_overlap = len(q & head) / len(q)
    return 0.55 * cosine + 0.30 * coverage + 0.15 * head_overlap


LLM_RERANK_SYSTEM = (
    "You judge search results. Given a question and a note excerpt, reply with a single "
    "integer from 0 to 10 for how useful the excerpt is to answer the question. Digits only."
)


def llm_score(chat: ChatModel, query: str, chunk: ChunkRow) -> float:
    prompt = (
        f"Question: {query}\n\nExcerpt from '{chunk.title}' ({chunk.heading or 'top'}):\n"
        f"{chunk.text[:900]}\n\nScore (0-10):"
    )
    reply = chat.complete(LLM_RERANK_SYSTEM, prompt, max_tokens=4)
    m = re.search(r"\d+", reply)
    return min(10, int(m.group())) / 10 if m else 0.0


class Searcher:
    def __init__(self, store: Store, embedder: Embedder | None, chat: ChatModel | None = None):
        self.store = store
        self.embedder = embedder
        self.chat = chat

    def _vector(self, query: str, limit: int) -> tuple[list[int], dict[int, float]]:
        if self.embedder is None:
            return [], {}
        mat, ids = self.store.vectors()
        if not ids:
            return [], {}
        q = self.embedder.embed_query(query).astype(np.float32)
        q /= np.linalg.norm(q) + 1e-12
        sims = mat @ q
        order = np.argsort(-sims)[:limit]
        sim_by_id = {ids[i]: float(sims[i]) for i in range(len(ids))}
        return [ids[i] for i in order], sim_by_id

    def search(
        self,
        query: str,
        *,
        k: int = 6,
        mode: Mode = "hybrid",
        rerank: Rerank = "features",
        pool: int = 30,
        per_note: int = 2,
    ) -> list[Hit]:
        bm = self.store.bm25(query, pool) if mode in ("bm25", "hybrid") else []
        bm_ids = [i for i, _ in bm]
        vec_ids, sims = self._vector(query, pool) if mode in ("vector", "hybrid") else ([], {})

        if mode == "bm25":
            base = {doc: s for doc, s in bm}
        elif mode == "vector":
            base = {doc: sims[doc] for doc in vec_ids}
        else:
            base = rrf([bm_ids, vec_ids])
        ranked = sorted(base, key=lambda d: -base[d])[: max(pool, k)]
        rows = self.store.chunks_by_ids(ranked)
        bm_rank = {d: r for r, d in enumerate(bm_ids, 1)}
        vec_rank = {d: r for r, d in enumerate(vec_ids, 1)}

        hits = []
        for doc in ranked:
            if doc not in rows:
                continue
            signals = {"fused": base[doc]}
            if doc in bm_rank:
                signals["bm25_rank"] = bm_rank[doc]
            if doc in vec_rank:
                signals["vector_rank"] = vec_rank[doc]
            if doc in sims:
                signals["cosine"] = round(sims[doc], 4)
            hits.append(Hit(rows[doc], base[doc], signals))

        if rerank != "none" and hits:
            head = hits[: min(len(hits), 15 if rerank == "llm" else pool)]
            for h in head:
                if rerank == "llm" and self.chat is not None:
                    h.score = llm_score(self.chat, query, h.chunk) + 0.01 * h.score
                else:
                    h.score = feature_score(query, h.chunk, sims.get(h.chunk.id, 0.0))
                h.signals["rerank"] = round(h.score, 4)
            hits = sorted(head, key=lambda h: -h.score) + hits[len(head) :]

        # Keep the result list varied: at most `per_note` chunks from the same note.
        out: list[Hit] = []
        count: dict[str, int] = {}
        for h in hits:
            if count.get(h.chunk.path, 0) >= per_note:
                continue
            count[h.chunk.path] = count.get(h.chunk.path, 0) + 1
            out.append(h)
            if len(out) == k:
                break
        return out

"""Zero-dependency Hybrid Retrieval (Dense + BM25) with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9._-]+")


def tokenize(text: str) -> list[str]:
    """Tokenize text while preserving policy IDs, versions, and error codes."""
    return [t.lower() for t in TOKEN_PATTERN.findall(text or "")]


@dataclass(frozen=True)
class ScoredDoc:
    doc_id: str
    chunk_id: str
    text: str
    score: float
    source: str = "hybrid"

    @property
    def key(self) -> str:
        return f"{self.doc_id}:{self.chunk_id}"


def bm25_rank(
    query: str,
    documents: Sequence[ScoredDoc],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[ScoredDoc]:
    """Compute lightweight Okapi BM25 scores over candidate documents."""
    if not documents:
        return []

    q_tokens = tokenize(query)
    if not q_tokens:
        return []

    doc_tokens = [tokenize(d.text) for d in documents]
    doc_freqs = [Counter(t) for t in doc_tokens]
    doc_lens = [len(t) for t in doc_tokens]
    avgdl = sum(doc_lens) / len(doc_lens) if doc_lens else 1.0
    n_docs = len(documents)

    df: Counter[str] = Counter()
    for freq in doc_freqs:
        for term in set(freq.keys()):
            df[term] += 1

    scored: list[ScoredDoc] = []
    for doc, freq, dl in zip(documents, doc_freqs, doc_lens):
        score = 0.0
        for term in q_tokens:
            f = freq.get(term, 0)
            if f == 0:
                continue
            idf = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
            denom = f + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * (f * (k1 + 1.0) / denom)
        if score > 0.0:
            scored.append(
                ScoredDoc(
                    doc_id=doc.doc_id,
                    chunk_id=doc.chunk_id,
                    text=doc.text,
                    score=round(score, 6),
                    source="bm25",
                )
            )

    scored.sort(key=lambda d: d.score, reverse=True)
    return scored


def reciprocal_rank_fusion(
    ranked_lists: Iterable[Sequence[ScoredDoc]],
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[ScoredDoc]:
    """Fuse multiple ranked lists (e.g., Qdrant dense + BM25) via Reciprocal Rank Fusion."""
    rrf_scores: dict[str, float] = {}
    doc_map: dict[str, ScoredDoc] = {}

    for rlist in ranked_lists:
        for rank, doc in enumerate(rlist, start=1):
            key = doc.key
            doc_map.setdefault(key, doc)
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (rrf_k + rank)

    fused = [
        ScoredDoc(
            doc_id=doc_map[k].doc_id,
            chunk_id=doc_map[k].chunk_id,
            text=doc_map[k].text,
            score=round(score, 6),
            source="rrf_hybrid",
        )
        for k, score in rrf_scores.items()
    ]
    fused.sort(key=lambda d: d.score, reverse=True)
    return fused[:top_k]

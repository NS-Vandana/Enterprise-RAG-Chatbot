"""Deterministic citation verification and abstention gate for Enterprise-RAG-Chatbot (v2)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

CITATION_PATTERN = re.compile(r"\[([a-zA-Z0-9._-]+:[a-zA-Z0-9._-]+)\]")
ABSTENTION_TEXT = (
    "Insufficient verified evidence in active indexed documents to answer this request."
)


@dataclass(frozen=True)
class RetrievedChunk:
    doc_id: str
    chunk_id: str
    text: str
    score: float
    status: str = "active"
    allowed_roles: tuple[str, ...] = ("public",)

    @property
    def citation_key(self) -> str:
        return f"{self.doc_id}:{self.chunk_id}"


@dataclass(frozen=True)
class VerificationResult:
    verified: bool
    answer: str
    abstained: bool
    cited_keys: list[str] = field(default_factory=list)
    invalid_keys: list[str] = field(default_factory=list)
    reason: str = "ok"


def verify_citations(
    answer: str,
    retrieved_chunks: Iterable[RetrievedChunk],
    user_roles: Iterable[str],
    min_score: float = 0.25,
    require_citations: bool = True,
) -> VerificationResult:
    """Validate that every inline [doc_id:chunk_id] citation is active, retrieved, and RBAC-authorized."""
    chunks = list(retrieved_chunks)
    role_set = set(user_roles)

    authorized_active = {
        c.citation_key: c
        for c in chunks
        if c.status == "active"
        and c.score >= min_score
        and bool(role_set.intersection(c.allowed_roles))
    }

    if not authorized_active:
        return VerificationResult(
            verified=False,
            answer=ABSTENTION_TEXT,
            abstained=True,
            reason="no_authorized_active_evidence",
        )

    cited_keys = list(dict.fromkeys(CITATION_PATTERN.findall(answer or "")))
    if require_citations and not cited_keys:
        return VerificationResult(
            verified=False,
            answer=ABSTENTION_TEXT,
            abstained=True,
            reason="missing_inline_citations",
        )

    invalid_keys = [k for k in cited_keys if k not in authorized_active]
    if invalid_keys:
        return VerificationResult(
            verified=False,
            answer=ABSTENTION_TEXT,
            abstained=True,
            cited_keys=cited_keys,
            invalid_keys=invalid_keys,
            reason="invalid_or_unauthorized_citation",
        )

    return VerificationResult(
        verified=True,
        answer=answer,
        abstained=False,
        cited_keys=cited_keys,
        reason="ok",
    )

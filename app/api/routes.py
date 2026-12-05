import json
from datetime import date
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.core.config import (
    ClearanceTier,
    ROLE_CLEARANCE_MAP,
    get_nim_client,
    nim_limiter,
    settings,
)
from app.ingestion.temporal_ingestor import ingest_policy_document
from app.retrieval.shadow_retriever import retrieve_with_rbac_shadow
from app.storage.schema import init_duckdb
from app.verification.claim_auditor import verify_and_sign_response

router = APIRouter()


class IngestRequest(BaseModel):
    doc_family_id: str = Field(..., example="uae-travel-policy")
    title: str = Field(..., example="UAE Corporate Travel & Per Diem Policy")
    version: str = Field(..., example="v2.0")
    effective_from: date = Field(..., example="2026-11-01")
    clearance_tier: ClearanceTier = Field(default=ClearanceTier.INTERNAL)
    markdown_text: str


class QueryRequest(BaseModel):
    query: str
    user_role: str = Field(default="analyst", example="analyst")
    include_superseded: bool = Field(default=False)


@router.post("/ingest")
def ingest_endpoint(req: IngestRequest):
    return ingest_policy_document(
        doc_family_id=req.doc_family_id,
        title=req.title,
        version=req.version,
        effective_from=req.effective_from,
        markdown_text=req.markdown_text,
        clearance_tier=req.clearance_tier,
    )


@router.post("/query")
def query_endpoint(req: QueryRequest):
    clearance = ROLE_CLEARANCE_MAP.get(req.user_role.lower(), ClearanceTier.PUBLIC)
    retrieval = retrieve_with_rbac_shadow(
        query=req.query,
        user_clearance=clearance,
        include_superseded=req.include_superseded,
        top_k=4,
    )
    chunks = retrieval["chunks"]
    redacted_count = retrieval["redacted_chunks_matched"]

    if not chunks:
        return verify_and_sign_response(
            query=req.query,
            user_role=req.user_role,
            draft_answer="",
            chunks=[],
            redacted_chunks_matched=redacted_count,
        )

    context_block = "\n\n".join(
        [
            f"--- SOURCE {i}: {c['title']} ({c['version']}, effective {c['effective_from']}) ---\n{c['text']}"
            for i, c in enumerate(chunks)
        ]
    )

    client = get_nim_client()
    nim_limiter.wait()
    completion = client.chat.completions.create(
        model=settings.nim_reasoning_llm,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer strictly using ONLY facts and numbers explicitly written in the provided SOURCE chunks. "
                    "Never calculate derived percentages, ratios, or differences. If a metric is not explicitly stated, state that it is not reported in the active source. Be concise and factual."
                ),
            },
            {
                "role": "user",
                "content": f"SOURCES:\n{context_block}\n\nQUESTION: {req.query}",
            },
        ],
        temperature=0.1,
        max_tokens=600,
    )
    draft_answer = completion.choices[0].message.content or ""

    return verify_and_sign_response(
        query=req.query,
        user_role=req.user_role,
        draft_answer=draft_answer,
        chunks=chunks,
        redacted_chunks_matched=redacted_count,
    )


@router.get("/diff/{doc_family_id}")
def get_policy_diff(doc_family_id: str):
    db = init_duckdb()
    row = db.execute(
        """
        SELECT old_doc_id, new_doc_id, diff_summary, created_at
        FROM supersession_diffs
        WHERE doc_family_id = ?
        ORDER BY created_at DESC LIMIT 1
        """,
        [doc_family_id],
    ).fetchone()
    if not row:
        raise HTTPException(
            status_code=404, detail="No supersession diff found for this doc_family_id."
        )
    return {
        "doc_family_id": doc_family_id,
        "old_doc_id": row[0],
        "new_doc_id": row[1],
        "diff": json.loads(row[2]),
        "recorded_at": str(row[3]),
    }


@router.get("/telemetry/gaps")
def get_corpus_gaps():
    db = init_duckdb()
    rows = db.execute(
        """
        SELECT query_text, user_role, gap_reason, top_score, created_at
        FROM corpus_gaps
        ORDER BY created_at DESC LIMIT 25
        """
    ).fetchall()
    return {
        "total_logged_gaps": len(rows),
        "gaps": [
            {
                "query": r[0],
                "user_role": r[1],
                "reason": r[2],
                "score": r[3],
                "timestamp": str(r[4]),
            }
            for r in rows
        ],
    }

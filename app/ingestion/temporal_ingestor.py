import hashlib
import json
import re
import uuid
from datetime import date
from typing import Optional

from deepdiff import DeepDiff
from app.core.sparse_bm25 import build_sparse_vector
from qdrant_client import models

from app.core.config import ClearanceTier, get_nim_client, nim_limiter, settings
from app.storage.schema import init_duckdb, init_qdrant

def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def embed_texts_nim(texts: list[str], input_type: str = "passage") -> list[list[float]]:
    client = get_nim_client()
    vectors: list[list[float]] = []
    batch_size = 16

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        nim_limiter.wait()
        resp = client.embeddings.create(
            input=batch,
            model=settings.nim_embed_model,
            encoding_format="float",
            extra_body={"input_type": input_type, "truncate": "END"},
        )
        vectors.extend([item.embedding[: settings.embed_dim] for item in resp.data])
    return vectors


def chunk_markdown_with_spans(markdown_text: str, max_chars: int = 1200) -> list[dict]:
    sections = re.split(r"(?=\n#{1,3}\s)", markdown_text)
    chunks: list[dict] = []
    cursor = 0

    for sec in sections:
        if not sec.strip():
            cursor += len(sec)
            continue

        start_idx = markdown_text.find(sec, cursor)
        if start_idx == -1:
            start_idx = cursor

        for offset in range(0, len(sec), max_chars):
            piece = sec[offset : offset + max_chars]
            if not piece.strip():
                continue
            c_start = start_idx + offset
            c_end = c_start + len(piece)
            chunks.append(
                {
                    "text": piece.strip(),
                    "char_start": c_start,
                    "char_end": c_end,
                    "chunk_sha256": _sha256(piece.strip()),
                }
            )
        cursor = start_idx + len(sec)

    return chunks


def ingest_policy_document(
    doc_family_id: str,
    title: str,
    version: str,
    effective_from: date,
    markdown_text: str,
    clearance_tier: ClearanceTier = ClearanceTier.INTERNAL,
) -> dict:
    db = init_duckdb()
    qdrant = init_qdrant()

    doc_id = f"{doc_family_id}::{version}::{uuid.uuid4().hex[:8]}"
    file_hash = _sha256(markdown_text)

    prior = db.execute(
        """
        SELECT doc_id, version, raw_markdown
        FROM document_versions
        WHERE doc_family_id = ? AND status = 'active'
        ORDER BY effective_from DESC LIMIT 1
        """,
        [doc_family_id],
    ).fetchone()

    supersedes_doc_id: Optional[str] = None

    if prior:
        old_doc_id, old_version, old_md = prior
        supersedes_doc_id = old_doc_id

        db.execute(
            """
            UPDATE document_versions
            SET status = 'superseded', effective_to = ?
            WHERE doc_id = ?
            """,
            [effective_from.isoformat(), old_doc_id],
        )

        qdrant.set_payload(
            collection_name=settings.qdrant_collection,
            payload={"status": "superseded", "superseded_by": doc_id},
            points=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id", match=models.MatchValue(value=old_doc_id)
                        )
                    ]
                )
            ),
        )

        old_lines = [l.strip() for l in old_md.splitlines() if l.strip()]
        new_lines = [l.strip() for l in markdown_text.splitlines() if l.strip()]
        raw_diff = DeepDiff(old_lines, new_lines, ignore_order=False).to_dict()
        diff_summary = {
            "from_version": old_version,
            "to_version": version,
            "changes": json.loads(json.dumps(raw_diff, default=str)),
        }
        db.execute(
            """
            INSERT INTO supersession_diffs (diff_id, doc_family_id, old_doc_id, new_doc_id, diff_summary)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                uuid.uuid4().hex,
                doc_family_id,
                old_doc_id,
                doc_id,
                json.dumps(diff_summary),
            ],
        )

    db.execute(
        """
        INSERT INTO document_versions
        (doc_id, doc_family_id, title, version, effective_from, status, supersedes_doc_id, clearance_tier, file_sha256, raw_markdown)
        VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?, ?)
        """,
        [
            doc_id,
            doc_family_id,
            title,
            version,
            effective_from.isoformat(),
            supersedes_doc_id,
            int(clearance_tier),
            file_hash,
            markdown_text,
        ],
    )

    chunks = chunk_markdown_with_spans(markdown_text)
    texts = [c["text"] for c in chunks]
    dense_vecs = embed_texts_nim(texts, input_type="passage")
    sparse_vecs = [build_sparse_vector(t) for t in texts]

    points = []
    for idx, (chunk, d_vec, s_vec) in enumerate(zip(chunks, dense_vecs, sparse_vecs)):
        points.append(
            models.PointStruct(
                id=uuid.uuid4().hex,
                vector={
                    "dense": d_vec,
                    "bm25": s_vec,
                },
                payload={
                    "doc_id": doc_id,
                    "doc_family_id": doc_family_id,
                    "title": title,
                    "version": version,
                    "effective_from": effective_from.isoformat(),
                    "status": "active",
                    "clearance_tier": int(clearance_tier),
                    "chunk_index": idx,
                    "char_start": chunk["char_start"],
                    "char_end": chunk["char_end"],
                    "chunk_sha256": chunk["chunk_sha256"],
                    "text": chunk["text"],
                },
            )
        )

    qdrant.upsert(collection_name=settings.qdrant_collection, points=points)

    return {
        "doc_id": doc_id,
        "status": "active",
        "superseded_prior_doc_id": supersedes_doc_id,
        "chunks_indexed": len(points),
        "diff_recorded": bool(supersedes_doc_id),
    }

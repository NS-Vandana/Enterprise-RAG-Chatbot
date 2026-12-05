import os
import duckdb
from qdrant_client import QdrantClient, models
from app.core.config import settings


def init_duckdb() -> duckdb.DuckDBPyConnection:
    os.makedirs(os.path.dirname(settings.duckdb_path), exist_ok=True)
    conn = duckdb.connect(settings.duckdb_path)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS document_versions (
            doc_id VARCHAR PRIMARY KEY,
            doc_family_id VARCHAR NOT NULL,
            title VARCHAR NOT NULL,
            version VARCHAR NOT NULL,
            effective_from DATE NOT NULL,
            effective_to DATE,
            status VARCHAR NOT NULL,
            supersedes_doc_id VARCHAR,
            clearance_tier INTEGER NOT NULL,
            file_sha256 VARCHAR NOT NULL,
            raw_markdown VARCHAR NOT NULL,
            ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS supersession_diffs (
            diff_id VARCHAR PRIMARY KEY,
            doc_family_id VARCHAR NOT NULL,
            old_doc_id VARCHAR NOT NULL,
            new_doc_id VARCHAR NOT NULL,
            diff_summary JSON NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS audit_receipts (
            receipt_id VARCHAR PRIMARY KEY,
            query_text VARCHAR NOT NULL,
            user_role VARCHAR NOT NULL,
            answer_text VARCHAR NOT NULL,
            citations_json JSON NOT NULL,
            redacted_docs_count INTEGER NOT NULL,
            entailment_score DOUBLE NOT NULL,
            receipt_sha256 VARCHAR NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS corpus_gaps (
            gap_id VARCHAR PRIMARY KEY,
            query_text VARCHAR NOT NULL,
            user_role VARCHAR NOT NULL,
            gap_reason VARCHAR NOT NULL,
            top_score DOUBLE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)

    return conn


_qdrant_client: QdrantClient | None = None


def init_qdrant() -> QdrantClient:
    global _qdrant_client
    if _qdrant_client is not None:
        return _qdrant_client
    os.makedirs(settings.qdrant_local_path, exist_ok=True)
    client = QdrantClient(path=settings.qdrant_local_path)

    if not client.collection_exists(settings.qdrant_collection):
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config={
                "dense": models.VectorParams(
                    size=settings.embed_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(
                    modifier=models.Modifier.IDF
                )
            },
        )

        for field_name, field_schema in [
            ("status", models.PayloadSchemaType.KEYWORD),
            ("doc_family_id", models.PayloadSchemaType.KEYWORD),
            ("clearance_tier", models.PayloadSchemaType.INTEGER),
            ("effective_from", models.PayloadSchemaType.KEYWORD),
        ]:
            client.create_payload_index(
                collection_name=settings.qdrant_collection,
                field_name=field_name,
                field_schema=field_schema,
            )

    _qdrant_client = client
    return client

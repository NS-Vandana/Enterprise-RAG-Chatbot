import httpx
from app.core.sparse_bm25 import build_sparse_vector
from qdrant_client import models

from app.core.config import ClearanceTier, nim_limiter, settings
from app.ingestion.temporal_ingestor import embed_texts_nim
from app.storage.schema import init_qdrant

def rerank_with_nim(query: str, passages: list[dict], top_n: int = 4) -> list[dict]:
    if not passages:
        return []

    nim_limiter.wait()
    model_slug = settings.nim_rerank_model.replace(".", "_")
    url = f"https://ai.api.nvidia.com/v1/retrieval/{model_slug}/reranking"
    headers = {
        "Authorization": f"Bearer {settings.nvidia_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.nim_rerank_model,
        "query": {"text": query},
        "passages": [{"text": p["text"]} for p in passages],
        "truncate": "END",
    }

    try:
        with httpx.Client(timeout=20.0) as client:
            res = client.post(url, headers=headers, json=payload)
            res.raise_for_status()
            rankings = res.json().get("rankings", [])
            reranked = []
            for r in rankings[:top_n]:
                item = dict(passages[r["index"]])
                item["rerank_score"] = r.get("logit", 0.0)
                reranked.append(item)
            return reranked
    except Exception:
        for p in passages[:top_n]:
            p["rerank_score"] = p.get("rrf_score", 0.0)
        return passages[:top_n]


def retrieve_with_rbac_shadow(
    query: str,
    user_clearance: ClearanceTier,
    include_superseded: bool = False,
    top_k: int = 4,
) -> dict:
    qdrant = init_qdrant()
    dense_q = embed_texts_nim([query], input_type="query")[0]
    sparse_vec = build_sparse_vector(query)

    base_conditions: list[models.Condition] = []
    if not include_superseded:
        base_conditions.append(
            models.FieldCondition(
                key="status", match=models.MatchValue(value="active")
            )
        )

    auth_filter = models.Filter(
        must=base_conditions
        + [
            models.FieldCondition(
                key="clearance_tier",
                range=models.Range(lte=int(user_clearance)),
            )
        ]
    )

    auth_results = qdrant.query_points(
        collection_name=settings.qdrant_collection,
        prefetch=[
            models.Prefetch(
                query=dense_q, using="dense", filter=auth_filter, limit=15
            ),
            models.Prefetch(
                query=sparse_vec, using="bm25", filter=auth_filter, limit=15
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=12,
        with_payload=True,
    )

    candidates = []
    for pt in auth_results.points:
        p = dict(pt.payload)
        p["rrf_score"] = pt.score
        candidates.append(p)

    shadow_filter = models.Filter(
        must=base_conditions
        + [
            models.FieldCondition(
                key="clearance_tier",
                range=models.Range(gt=int(user_clearance)),
            )
        ]
    )
    shadow_hits = qdrant.query_points(
        collection_name=settings.qdrant_collection,
        query=dense_q,
        using="dense",
        query_filter=shadow_filter,
        score_threshold=0.45,
        limit=20,
        with_payload=False,
    )
    restricted_doc_count = len(shadow_hits.points)
    reranked_chunks = rerank_with_nim(query, candidates, top_n=top_k)

    return {
        "chunks": reranked_chunks,
        "redacted_chunks_matched": restricted_doc_count,
    }

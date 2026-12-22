from src.hybrid_retriever import ScoredDoc, bm25_rank, reciprocal_rank_fusion


def test_bm25_surfaces_exact_policy_code():
    docs = [
        ScoredDoc("d1", "c1", "General tax compliance guidance for businesses.", 0.90, "dense"),
        ScoredDoc("d2", "c2", "Form FTA-VAT-2026 must be filed within 28 days.", 0.50, "dense"),
        ScoredDoc("d3", "c3", "Overview of corporate finance policies.", 0.85, "dense"),
    ]
    bm25_hits = bm25_rank("FTA-VAT-2026 filing deadline", docs)
    assert len(bm25_hits) >= 1
    assert bm25_hits[0].key == "d2:c2"


def test_rrf_boosts_consensus_document():
    dense = [
        ScoredDoc("d1", "c1", "General overview.", 0.91, "dense"),
        ScoredDoc("d2", "c2", "Clause 14.2 refund terms.", 0.84, "dense"),
    ]
    bm25 = [
        ScoredDoc("d2", "c2", "Clause 14.2 refund terms.", 4.2, "bm25"),
        ScoredDoc("d3", "c3", "Unrelated refund FAQ.", 1.1, "bm25"),
    ]
    fused = reciprocal_rank_fusion([dense, bm25], top_k=2)
    assert len(fused) == 2
    assert fused[0].key == "d2:c2"
    assert fused[0].source == "rrf_hybrid"


def test_rrf_empty_inputs():
    assert reciprocal_rank_fusion([], top_k=5) == []

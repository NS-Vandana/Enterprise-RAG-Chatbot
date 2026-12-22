from src.citation_verifier import ABSTENTION_TEXT, RetrievedChunk, verify_citations
from src.temporal_filter import build_active_rbac_filter


def test_valid_citation_passes():
    chunks = [
        RetrievedChunk(
            doc_id="policy_2026",
            chunk_id="c1",
            text="Standard refund window is 30 days.",
            score=0.82,
            status="active",
            allowed_roles=("employee", "hr"),
        )
    ]
    res = verify_citations(
        answer="Refunds are allowed within 30 days [policy_2026:c1].",
        retrieved_chunks=chunks,
        user_roles=["employee"],
    )
    assert res.verified is True
    assert res.abstained is False
    assert res.cited_keys == ["policy_2026:c1"]


def test_stale_or_fabricated_citation_abstains():
    chunks = [
        RetrievedChunk(
            doc_id="policy_2025",
            chunk_id="c1",
            text="Old 14-day refund window.",
            score=0.90,
            status="archived",
            allowed_roles=("employee",),
        )
    ]
    res = verify_citations(
        answer="Refunds are allowed within 14 days [policy_2025:c1].",
        retrieved_chunks=chunks,
        user_roles=["employee"],
    )
    assert res.verified is False
    assert res.abstained is True
    assert res.answer == ABSTENTION_TEXT


def test_missing_citation_abstains():
    chunks = [
        RetrievedChunk(
            doc_id="policy_2026",
            chunk_id="c2",
            text="Remote work requires manager approval.",
            score=0.75,
            status="active",
            allowed_roles=("employee",),
        )
    ]
    res = verify_citations(
        answer="Remote work requires manager approval.",
        retrieved_chunks=chunks,
        user_roles=["employee"],
    )
    assert res.verified is False
    assert res.reason == "missing_inline_citations"


def test_rbac_blocks_cross_role_citation():
    chunks = [
        RetrievedChunk(
            doc_id="exec_memo",
            chunk_id="c9",
            text="Confidential M&A terms.",
            score=0.95,
            status="active",
            allowed_roles=("executive",),
        )
    ]
    res = verify_citations(
        answer="M&A terms [exec_memo:c9].",
        retrieved_chunks=chunks,
        user_roles=["intern"],
    )
    assert res.verified is False
    assert res.abstained is True


def test_temporal_filter_structure():
    flt = build_active_rbac_filter(user_roles=["finance", "admin"], as_of_iso="2026-12-22")
    assert len(flt.must) == 3

"""Offline golden evaluation harness for Enterprise-RAG-Chatbot (v2)."""

from __future__ import annotations

import json
from pathlib import Path

from src.citation_verifier import RetrievedChunk, verify_citations
from src.hybrid_retriever import ScoredDoc, bm25_rank, reciprocal_rank_fusion

CORPUS = [
    RetrievedChunk("fta_2026", "c2", "Form FTA-VAT-2026 must be filed within 28 days.", 0.85, "active", ("finance", "admin")),
    RetrievedChunk("policy_2025", "c1", "Old 14-day refund window.", 0.90, "archived", ("employee",)),
    RetrievedChunk("policy_2026", "c1", "Standard refund window is 30 days.", 0.82, "active", ("employee", "hr")),
    RetrievedChunk("policy_2026", "c3", "Remote work requires manager approval.", 0.78, "active", ("employee",)),
    RetrievedChunk("exec_memo", "c9", "Confidential M&A terms.", 0.95, "active", ("executive",)),
]


def run_eval(golden_path: str | Path = "evals/golden_set.jsonl") -> dict[str, float]:
    path = Path(golden_path)
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]

    passed = 0
    for case in cases:
        res = verify_citations(
            answer=case["answer"],
            retrieved_chunks=CORPUS,
            user_roles=case["user_roles"],
        )
        if res.abstained == case["expect_abstain"]:
            passed += 1

    # Check hybrid RRF top-1 recall on exact policy code
    dense_docs = [ScoredDoc(c.doc_id, c.chunk_id, c.text, c.score, "dense") for c in CORPUS]
    bm25_docs = bm25_rank("FTA-VAT-2026 filing deadline", dense_docs)
    fused = reciprocal_rank_fusion([dense_docs, bm25_docs], top_k=3)
    rrf_hit = 1.0 if fused and fused[0].key == "fta_2026:c2" else 0.0

    return {
        "total_cases": len(cases),
        "citation_and_rbac_pass_rate": round(passed / len(cases), 4) if cases else 0.0,
        "hybrid_rrf_top1_exact_code_hit": rrf_hit,
    }


if __name__ == "__main__":
    metrics = run_eval()
    print(json.dumps(metrics, indent=2))


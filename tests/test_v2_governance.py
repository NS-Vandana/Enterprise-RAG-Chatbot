import hashlib
import json
from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient

from app.core.config import ClearanceTier, settings
from app.core.sparse_bm25 import build_sparse_vector
import app.storage.schema as schema_mod


@pytest.fixture()
def isolated_client(tmp_path, monkeypatch):
    """Spin up an isolated DuckDB + Qdrant sandbox per test without touching ./data/."""
    monkeypatch.setattr(settings, "duckdb_path", str(tmp_path / "test_gov.duckdb"))
    monkeypatch.setattr(settings, "qdrant_local_path", str(tmp_path / "test_qdrant"))
    monkeypatch.setattr(schema_mod, "_qdrant_client", None)

    def fake_embed_create(**kwargs):
        inputs = kwargs.get("input", [])
        if isinstance(inputs, str):
            inputs = [inputs]
        data = []
        for idx, t in enumerate(inputs):
            vec = [0.0] * 1024
            for tok in t.lower().split():
                slot = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16) % 1024
                vec[slot] += 1.0
            norm = sum(x * x for x in vec) ** 0.5 or 1.0
            data.append(MagicMock(index=idx, embedding=[x / norm for x in vec]))
        return MagicMock(data=data)

    def fake_chat_create(**kwargs):
        prompt = kwargs["messages"][0]["content"]
        content = (
            "[]"
            if "compliance entailment auditor" in prompt
            else "Total Q3 revenue was $4.2M. Gross margin in Q3 was 74%."
        )
        return MagicMock(choices=[MagicMock(message=MagicMock(content=content))])

    mock_nim = MagicMock()
    mock_nim.embeddings.create.side_effect = fake_embed_create
    mock_nim.chat.completions.create.side_effect = fake_chat_create

    def fake_httpx_post(url, *args, **kwargs):
        payload = kwargs.get("json", {})
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        if "passages" in payload:
            passages = payload.get("passages", [])
            resp.json.return_value = {
                "rankings": [{"index": i, "logit": 1.0 - (i * 0.01)} for i in range(len(passages))]
            }
        else:
            inputs = payload.get("input", [])
            if isinstance(inputs, str):
                inputs = [inputs]
            data = []
            for idx, t in enumerate(inputs):
                h = hashlib.sha256(t.encode("utf-8")).digest()
                base = [((b / 255.0) - 0.5) for b in h] * 32
                data.append({"index": idx, "embedding": base[:1024]})
            resp.json.return_value = {"data": data}
        return resp

    with (
        patch("app.ingestion.temporal_ingestor.get_nim_client", return_value=mock_nim),
        patch("app.retrieval.shadow_retriever.httpx.post", side_effect=fake_httpx_post),
        patch("app.api.routes.get_nim_client", return_value=mock_nim),
        patch("app.verification.claim_auditor.get_nim_client", return_value=mock_nim),
    ):
        from app.main import app

        with TestClient(app) as client:
            yield client

    if schema_mod._qdrant_client is not None:
        schema_mod._qdrant_client.close()
        schema_mod._qdrant_client = None


def test_sparse_bm25_deterministic():
    v1 = build_sparse_vector("Total Q3 revenue reached $4.2M")
    v2 = build_sparse_vector("Total Q3 revenue reached $4.2M")
    assert len(v1.indices) > 0
    assert v1.indices == v2.indices
    assert v1.values == v2.values
    assert build_sparse_vector("the and of").indices == []


def test_temporal_supersession_and_diff(isolated_client):
    r_q2 = isolated_client.post(
        "/api/v2/ingest",
        json={
            "doc_family_id": "fin-quarterly",
            "title": "Financial Report",
            "version": "Q2",
            "effective_from": "2026-07-01",
            "markdown_text": "# Q2 Report\nTotal Q2 revenue reached $42.5M.",
            "clearance_tier": ClearanceTier.EXECUTIVE.value,
        },
    )
    assert r_q2.status_code == 200
    assert r_q2.json()["diff_recorded"] is False

    r_q3 = isolated_client.post(
        "/api/v2/ingest",
        json={
            "doc_family_id": "fin-quarterly",
            "title": "Financial Report",
            "version": "Q3",
            "effective_from": "2026-10-01",
            "markdown_text": "# Q3 Report\nTotal Q3 revenue was $4.2M. Gross margin in Q3 was 74%.",
            "clearance_tier": ClearanceTier.EXECUTIVE.value,
        },
    )
    assert r_q3.status_code == 200
    body_q3 = r_q3.json()
    assert body_q3["superseded_prior_doc_id"] == r_q2.json()["doc_id"]
    assert body_q3["diff_recorded"] is True

    diff_resp = isolated_client.get("/api/v2/diff/fin-quarterly")
    assert diff_resp.status_code == 200
    assert diff_resp.json()["diff"]["to_version"] == "Q3"


def test_rbac_redacted_shadow_and_executive_receipt(isolated_client):
    isolated_client.post(
        "/api/v2/ingest",
        json={
            "doc_family_id": "fin-quarterly",
            "title": "Financial Report",
            "version": "Q3",
            "effective_from": "2026-10-01",
            "markdown_text": "Total Q3 revenue was $4.2M. Gross margin in Q3 was 74%.",
            "clearance_tier": ClearanceTier.EXECUTIVE.value,
        },
    )

    analyst_resp = isolated_client.post(
        "/api/v2/query",
        json={"query": "What was Q3 revenue?", "user_role": "analyst"},
    )
    assert analyst_resp.status_code == 200
    a_data = analyst_resp.json()
    assert a_data["redacted_chunks_matched"] >= 1
    assert "4.2M" not in a_data["verified_answer"]
    assert "higher-clearance document(s)" in a_data["verified_answer"]

    exec_resp = isolated_client.post(
        "/api/v2/query",
        json={"query": "What was Q3 revenue and gross margin?", "user_role": "executive"},
    )
    assert exec_resp.status_code == 200
    e_data = exec_resp.json()
    assert e_data["redacted_chunks_matched"] == 0
    assert e_data["entailment_score"] == 1.0
    assert len(e_data["citations"]) == 2
    assert e_data["citations"][0]["char_end"] > e_data["citations"][0]["char_start"]

    expected_hash = hashlib.sha256(
        json.dumps(
            {
                "query": "What was Q3 revenue and gross margin?",
                "user_role": "executive",
                "final_answer": e_data["verified_answer"],
                "citations": e_data["citations"],
                "redacted_chunks_matched": e_data["redacted_chunks_matched"],
                "entailment_score": e_data["entailment_score"],
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    assert e_data["receipt_sha256"] == expected_hash


def test_unverified_numeric_hallucination_flagged(isolated_client):
    isolated_client.post(
        "/api/v2/ingest",
        json={
            "doc_family_id": "hr-manual",
            "title": "HR Policy Manual",
            "version": "v1.0",
            "effective_from": "2026-01-01",
            "markdown_text": "Employees receive 24 days of annual paid leave.",
            "clearance_tier": ClearanceTier.INTERNAL.value,
        },
    )

    resp = isolated_client.post(
        "/api/v2/query",
        json={"query": "How many leave days do employees get?", "user_role": "analyst"},
    )
    data = resp.json()
    assert data["entailment_score"] == 0.0
    assert "[Unverified Inference - Flagged]" in data["verified_answer"]

    gaps = isolated_client.get("/api/v2/telemetry/gaps").json()
    assert gaps["total_logged_gaps"] >= 1

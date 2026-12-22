# Enterprise RAG Chatbot (v2)

> **Governance-first Retrieval-Augmented Generation built for regulated environments: temporal freshness, role-based access isolation, deterministic citation verification, and tamper-evident auditability.**

Standard enterprise RAG pipelines fail in production because they retrieve superseded policies alongside active ones, silently drop restricted documents without transparency, and generate unverified claims with no audit trail. **v2** solves those failure modes deterministically.

> *Note: Internal orchestration logic, scoring thresholds, vendor adapters, and proprietary verification policies are intentionally abstracted from this public overview.*

---

## Core Capabilities

* **Temporal Supersession & Freshness:** Automatically tracks document lifecycle states so superseded policies are excluded from active retrieval and auditable over time.
* **Redacted-Aware Access Control (RBAC):** Enforces role-scoped retrieval boundaries while surfacing safe, non-leaking transparency when restricted records exist.
* **Hybrid Retrieval (Dense + Keyword Fusion):** Combines semantic search with exact-match lexical ranking so policy IDs, clause numbers, and error codes rank alongside conceptual queries.
* **Deterministic Citation Verification & Abstention:** Validates every inline `[doc_id:chunk_id]` reference against active, authorized evidence before returning a response; cleanly abstains when evidence is missing, stale, or unauthorized.
* **Tamper-Evident Audit Receipts:** Produces verifiable, repeatable audit records for every response without exposing sensitive source content.

---

## Verified Benchmarks (Offline Golden Eval)

| Evaluation Gate | Result | Scope |
| :--- | :---: | :--- |
| **Offline Unit & Integration Suite** | `9 / 9 passed` | Hybrid fusion, temporal filter, citation verifier, RBAC (`1.98s`) |
| **Citation & RBAC Pass Rate** | `1.00` (5/5) | Active, stale/archived, missing-citation, and cross-role cases |
| **Hybrid Top-1 Exact Code Hit** | `1.00` | Exact policy identifier retrieval over generic semantic matches |

---

## Quick Verification

```bash
python -m pytest -v
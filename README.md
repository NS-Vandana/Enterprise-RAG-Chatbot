# Verifiable Temporal Enterprise RAG (v2.0)

> **Governance-first Retrieval-Augmented Generation powered by NVIDIA NIM (Nemotron), Hybrid Qdrant Search (Dense + Zero-Dependency BM25), DuckDB Temporal Lineage, Redacted-Aware RBAC, and Cryptographic SHA-256 Claim Receipts.**
>
> *Looking for the v1.0 LangChain + Groq/Azure OpenAI + React architecture? See [`docs/README_v1.md`](docs/README_v1.md).*

Standard enterprise RAG pipelines fail in regulated environments because they retrieve superseded policies alongside active ones, silently drop restricted documents without transparency, and generate unverified claims with no audit trail. **v2.0** solves all four failure modes deterministically.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Ingestion["1. Temporal Ingestion & Auto-Supersession"]
        DOC[Policy Markdown + Clearance Tier] --> HASH[SHA-256 File & Chunk Hashing]
        HASH --> DIFF{Prior Active Version?}
        DIFF -- Yes --> SUPER[Retire Prior Version + Record DeepDiff in DuckDB]
        DIFF -- No --> EMBED
        SUPER --> EMBED[NVIDIA NIM Nemotron Embed + Zero-Dep BM25]
        EMBED --> QDRANT[(Qdrant Hybrid Store)]
    end

    subgraph Retrieval["2. Redacted-Aware Hybrid Retrieval"]
        Q[User Query + Role] --> AUTH[Authorized Filter: status=active & tier <= role]
        Q --> SHADOW[Shadow Filter: status=active & tier > role]
        AUTH --> RRF[Hybrid Dense + BM25 RRF Fusion]
        RRF --> RERANK[NVIDIA NIM Nemotron Reranker]
        SHADOW --> COUNT[Redacted Match Counter]
    end

    subgraph Verification["3. Claim-Level Entailment & Cryptographic Audit"]
        RERANK --> GEN[NVIDIA NIM Nemotron Reasoning LLM]
        GEN --> SPLIT[Sentence & Numeric Guardrail + Entailment Audit]
        SPLIT --> SPAN[Character-Span Provenance: char_start..char_end]
        SPAN --> RECEIPT[SHA-256 Audit Receipt -> DuckDB]
        SPLIT -->|entailment < 0.5| GAP[Corpus-Gap Radar -> DuckDB]
    end
import hashlib
import json
import re
import uuid
from app.core.config import get_nim_client, nim_limiter, settings
from app.storage.schema import init_duckdb


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s.strip()]


def _strip_source_tags(text: str) -> str:
    return re.sub(r"\(?SOURCE\s*\d+\)?", "", text, flags=re.IGNORECASE).strip()


def _extract_numbers(text: str) -> set[str]:
    cleaned = _strip_source_tags(text)
    return set(re.findall(r"\d+(?:\.\d+)?", cleaned))


def _find_best_chunk_idx(sentence: str, chunks: list[dict]) -> int:
    sent_nums = _extract_numbers(sentence)
    sent_words = set(re.findall(r"[a-z]{3,}", _strip_source_tags(sentence).lower()))
    best_idx, best_score = 0, -1.0
    for idx, c in enumerate(chunks):
        c_nums = _extract_numbers(c["text"])
        c_words = set(re.findall(r"[a-z]{3,}", c["text"].lower()))
        num_overlap = len(sent_nums & c_nums) * 3.0
        word_overlap = len(sent_words & c_words) / max(1, len(sent_words))
        score = num_overlap + word_overlap
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


def verify_and_sign_response(
    query: str,
    user_role: str,
    draft_answer: str,
    chunks: list[dict],
    redacted_chunks_matched: int,
) -> dict:
    db = init_duckdb()

    if not chunks:
        gap_reason = (
            "rbac_restricted_only" if redacted_chunks_matched > 0 else "low_relevance"
        )
        if gap_reason == "low_relevance":
            db.execute(
                """
                INSERT INTO corpus_gaps (gap_id, query_text, user_role, gap_reason, top_score)
                VALUES (?, ?, ?, ?, ?)
                """,
                [uuid.uuid4().hex, query, user_role, gap_reason, 0.0],
            )
        notice = (
            f" Note: {redacted_chunks_matched} higher-clearance document(s) matched this query and were excluded."
            if redacted_chunks_matched > 0
            else ""
        )
        return {
            "verified_answer": f"Insufficient verified active policy context to answer this query.{notice}",
            "citations": [],
            "entailment_score": 0.0,
            "redacted_chunks_matched": redacted_chunks_matched,
            "receipt_sha256": None,
        }

    combined_source = "\n".join(
        [f"[{c['doc_id']} v{c['version']}] {c['text']}" for c in chunks]
    )
    source_numbers = _extract_numbers(combined_source)
    sentences = _split_sentences(draft_answer)

    client = get_nim_client()
    nim_limiter.wait()
    audit_prompt = (
        "You are a strict compliance entailment auditor. Given SOURCE CHUNKS and a list of CLAIM SENTENCES, "
        "return ONLY a JSON array of objects with keys: 'index' (int), 'supported' (bool), and 'chunk_idx' (int, 0-based). "
        "Mark supported=false if a sentence introduces facts, dates, or numbers not explicitly stated in SOURCE CHUNKS.\n\n"
        f"SOURCE CHUNKS:\n{combined_source}\n\n"
        f"CLAIM SENTENCES:\n{json.dumps(list(enumerate(sentences)))}"
    )

    entailment_map: dict[int, tuple[bool, int]] = {}
    try:
        resp = client.chat.completions.create(
            model=settings.nim_fast_llm,
            messages=[{"role": "user", "content": audit_prompt}],
            temperature=0.0,
            max_tokens=512,
        )
        raw = resp.choices[0].message.content or "[]"
        json_match = re.search(r"\[.*\]", raw, re.DOTALL)
        parsed = json.loads(json_match.group(0)) if json_match else []
        for item in parsed:
            idx_val = int(item.get("index", item.get("idx", 0)))
            c_idx = int(item.get("chunk_idx", _find_best_chunk_idx(sentences[idx_val], chunks)))
            entailment_map[idx_val] = (
                bool(item.get("supported", False)),
                c_idx,
            )
    except Exception:
        pass

    if not entailment_map:
        for idx, sent in enumerate(sentences):
            sent_nums = _extract_numbers(sent)
            best_c = _find_best_chunk_idx(sent, chunks)
            nums_ok = sent_nums.issubset(source_numbers)
            entailment_map[idx] = (nums_ok, best_c)

    verified_sentences: list[str] = []
    citations: list[dict] = []
    supported_count = 0

    for idx, sent in enumerate(sentences):
        clean_sent = _strip_source_tags(sent)
        is_supported, c_idx = entailment_map.get(idx, (False, _find_best_chunk_idx(sent, chunks)))
        if not _extract_numbers(clean_sent).issubset(source_numbers):
            is_supported = False

        if is_supported and 0 <= c_idx < len(chunks):
            supported_count += 1
            src = chunks[c_idx]
            verified_sentences.append(f"{clean_sent} [{src['title']} {src['version']}]")
            citations.append(
                {
                    "sentence_index": idx,
                    "doc_id": src["doc_id"],
                    "title": src["title"],
                    "version": src["version"],
                    "effective_from": src["effective_from"],
                    "char_start": src["char_start"],
                    "char_end": src["char_end"],
                    "chunk_sha256": src["chunk_sha256"],
                }
            )
        else:
            verified_sentences.append(f"{clean_sent} [Unverified Inference - Flagged]")

    entailment_score = round(supported_count / max(1, len(sentences)), 3)

    if entailment_score < 0.5 and redacted_chunks_matched == 0:
        db.execute(
            """
            INSERT INTO corpus_gaps (gap_id, query_text, user_role, gap_reason, top_score)
            VALUES (?, ?, ?, 'unverified_claim', ?)
            """,
            [uuid.uuid4().hex, query, user_role, entailment_score],
        )

    final_answer = " ".join(verified_sentences)
    if redacted_chunks_matched > 0:
        final_answer += (
            f"\n\nGovernance Notice: {redacted_chunks_matched} higher-clearance document(s) "
            "matched this query and were excluded under your current RBAC tier."
        )

    receipt_payload = json.dumps(
        {
            "query": query,
            "user_role": user_role,
            "final_answer": final_answer,
            "citations": citations,
            "redacted_chunks_matched": redacted_chunks_matched,
            "entailment_score": entailment_score,
        },
        sort_keys=True,
    )
    receipt_sha256 = hashlib.sha256(receipt_payload.encode("utf-8")).hexdigest()

    db.execute(
        """
        INSERT INTO audit_receipts
        (receipt_id, query_text, user_role, answer_text, citations_json, redacted_docs_count, entailment_score, receipt_sha256)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            uuid.uuid4().hex,
            query,
            user_role,
            final_answer,
            json.dumps(citations),
            redacted_chunks_matched,
            entailment_score,
            receipt_sha256,
        ],
    )

    return {
        "verified_answer": final_answer,
        "citations": citations,
        "entailment_score": entailment_score,
        "redacted_chunks_matched": redacted_chunks_matched,
        "receipt_sha256": receipt_sha256,
    }

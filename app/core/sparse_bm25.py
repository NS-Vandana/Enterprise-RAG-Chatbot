import hashlib
import math
import re
from collections import Counter
from qdrant_client import models

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
    "to", "was", "were", "will", "with",
}


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def _term_to_index(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") & 0x7FFFFFFF


def build_sparse_vector(text: str, k1: float = 1.5) -> models.SparseVector:
    tokens = _tokenize(text)
    if not tokens:
        return models.SparseVector(indices=[], values=[])

    counts = Counter(tokens)
    avg_len = max(1.0, len(tokens))
    index_weights: dict[int, float] = {}

    for token, tf in counts.items():
        idx = _term_to_index(token)
        # Sublinear BM25 term-frequency saturation (Qdrant Modifier.IDF handles corpus IDF)
        weight = (tf * (k1 + 1.0)) / (tf + k1 * (0.25 + 0.75 * (len(tokens) / avg_len)))
        index_weights[idx] = index_weights.get(idx, 0.0) + round(weight, 6)

    sorted_items = sorted(index_weights.items())
    return models.SparseVector(
        indices=[k for k, _ in sorted_items],
        values=[v for _, v in sorted_items],
    )

"""Selective hybrid retrieval.

Combines semantic vector search with FTS5 keyword search, then applies a
similarity cutoff and recency weighting so that low-signal memories are
dropped *before* they can consume context-window tokens.

Scoring
-------
For every candidate memory::

    semantic = max(cosine(query, memory), 0.0)
    bm25     = 1 / (1 + max(bm25, 0.0))              # 1.0 for the best match
    coverage = share of the query's content tokens present in the memory
    keyword  = max(bm25, coverage)
    base     = (w_sem * semantic + w_kw * keyword) / (w_sem + w_kw)
    recency  = exp(-age_days / half_life_days)
    score    = base * (1 + recency_weight * recency)

Two keyword signals, not one: BM25 ranks whole documents, while ``coverage``
asks how much of *this query's* terminology the memory actually contains. A
memory that matches every technical token of the query ("ERR-0412 NODE-0412")
therefore outranks one that merely shares a couple of common words, and a
paraphrase that reuses the fact's vocabulary is still found when BM25 is thin
(FTS5 requires an AND match, so near-matches score nothing). ``coverage`` is
a ratio in 0..1, so it blends with the calibrated semantic score instead of
competing with raw BM25 magnitudes.

Candidates below ``min_similarity`` (raw cosine) or below ``min_score``
(final blended score) are discarded - the abstention guarantee.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from datetime import UTC, datetime

from .store import (
    DEFAULT_NAMESPACE,
    MemoryRecord,
    MemoryStore,
    content_tokens,
    validate_namespace,
)

__all__ = ["MemoryRetriever", "RetrievedMemory", "RetrieverConfig"]


@dataclass
class RetrieverConfig:
    """Tunable retrieval parameters."""

    limit: int = 5
    semantic_weight: float = 0.7
    keyword_weight: float = 0.3
    recency_weight: float = 0.25
    recency_half_life_days: float = 14.0
    min_similarity: float = 0.0
    min_score: float = 0.0
    candidate_k: int = 25

    @classmethod
    def from_env(cls) -> RetrieverConfig:
        """Build a config from environment variables (see README)."""
        return cls(
            limit=int(os.environ.get("UMEMB_SEARCH_LIMIT", "5")),
            min_similarity=float(os.environ.get("UMEMB_MIN_SIMILARITY", "0.0")),
            recency_weight=float(os.environ.get("UMEMB_RECENCY_WEIGHT", "0.25")),
            recency_half_life_days=float(os.environ.get("UMEMB_RECENCY_HALF_LIFE_DAYS", "14")),
        )


@dataclass
class RetrievedMemory:
    """A memory returned by search with its score breakdown."""

    record: MemoryRecord
    score: float
    similarity: float
    keyword_score: float
    recency: float

    def to_dict(self) -> dict[str, object]:
        payload = self.record.to_dict()
        payload.update(
            {
                "score": round(self.score, 4),
                "similarity": round(self.similarity, 4),
                "keyword_score": round(self.keyword_score, 4),
                "recency": round(self.recency, 4),
            }
        )
        return payload


def _parse_timestamp(value: str) -> datetime | None:
    if not value:
        return None
    try:
        # Python 3.11's fromisoformat accepts "Z" and offsets directly.
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


class MemoryRetriever:
    """Hybrid semantic + keyword retrieval with cutoff and recency weighting."""

    def __init__(self, store: MemoryStore, config: RetrieverConfig | None = None) -> None:
        self.store = store
        self.config = config or RetrieverConfig.from_env()

    def search(
        self,
        query: str,
        limit: int | None = None,
        min_similarity: float | None = None,
        min_score: float | None = None,
        now: datetime | None = None,
        namespace: str = DEFAULT_NAMESPACE,
    ) -> list[RetrievedMemory]:
        """Return the most relevant memories in ``namespace`` for ``query``, best first.

        Args:
            query: Natural-language query or fact text.
            limit: Maximum number of memories to return (default: config).
            min_similarity: Drop candidates whose raw cosine similarity is
                below this value (0..1). ``None`` uses the config value.
            min_score: Drop candidates whose blended score is below this value.
            now: Reference time for recency weighting (defaults to UTC now).
            namespace: Isolation partition to search (default: ``"default"``).
        """
        namespace = validate_namespace(namespace)
        query = (query or "").strip()
        if not query:
            return []
        limit = max(1, min(limit or self.config.limit, 100))
        min_similarity = self.config.min_similarity if min_similarity is None else min_similarity
        min_score = self.config.min_score if min_score is None else min_score
        now = now or datetime.now(UTC)
        candidate_k = max(self.config.candidate_k, limit)

        query_embedding = self.store.embed_query(query)
        # Both searches already return fully materialized records, so the blend
        # uses them directly instead of re-reading every candidate by id.
        merged: dict[str, MemoryRecord] = {}
        semantic_hits: dict[str, float] = {}
        for record, similarity in self.store.vector_search(
            query_embedding=query_embedding, limit=candidate_k, namespace=namespace
        ):
            merged[record.id] = record
            semantic_hits[record.id] = similarity
        keyword_hits: dict[str, float] = {}
        for record, score in self.store.keyword_search(
            query, limit=candidate_k, namespace=namespace
        ):
            merged.setdefault(record.id, record)
            keyword_hits[record.id] = score
        query_terms = set(content_tokens(query))

        results: list[RetrievedMemory] = []
        for record_id, record in merged.items():
            similarity = max(semantic_hits.get(record_id, 0.0), 0.0)
            keyword = max(keyword_hits.get(record_id, 0.0), self._coverage(record.text, query_terms))
            if similarity < min_similarity:
                continue
            weight_sum = self.config.semantic_weight + self.config.keyword_weight
            base = (
                self.config.semantic_weight * similarity + self.config.keyword_weight * keyword
            ) / (weight_sum or 1.0)
            recency = self._recency_factor(record.updated_at, now)
            score = base * (1.0 + self.config.recency_weight * recency)
            if score < min_score:
                continue
            results.append(
                RetrievedMemory(
                    record=record,
                    score=score,
                    similarity=similarity,
                    keyword_score=keyword,
                    recency=recency,
                )
            )

        results.sort(key=lambda hit: (hit.score, hit.record.updated_at), reverse=True)
        return results[:limit]

    def build_context(
        self,
        query: str,
        limit: int | None = None,
        min_similarity: float | None = None,
        max_chars: int = 2000,
        namespace: str = DEFAULT_NAMESPACE,
    ) -> str:
        """Render the selected memories in ``namespace`` as a compact context block.

        Returns an empty string when nothing passes the cutoff, so callers can
        skip injecting the block entirely.
        """
        hits = self.search(
            query, limit=limit, min_similarity=min_similarity, namespace=namespace
        )
        if not hits:
            return ""
        lines: list[str] = []
        budget = max(0, max_chars)
        for hit in hits:
            line = f"- {hit.record.text}"
            if len(line) + 1 > budget:
                break
            lines.append(line)
            budget -= len(line) + 1
        if not lines:
            return ""
        return "[Relevant memory facts]\n" + "\n".join(lines)

    @staticmethod
    def _coverage(text: str, query_terms: set[str]) -> float:
        """Share of the query's content tokens present in ``text`` (0..1)."""
        if not query_terms:
            return 0.0
        return len(query_terms.intersection(content_tokens(text))) / len(query_terms)

    def _recency_factor(self, updated_at: str, now: datetime) -> float:
        timestamp = _parse_timestamp(updated_at)
        if timestamp is None:
            return 0.0
        age_days = max(0.0, (now - timestamp).total_seconds() / 86400.0)
        half_life = max(self.config.recency_half_life_days, 1e-6)
        return math.exp(-age_days / half_life)

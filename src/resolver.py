"""Conflict-resolution engine.

Before a new fact is stored, the resolver looks at the most similar existing
memories and decides what to do with it:

``ADD``
    The fact is new -> insert it.
``UPDATE``
    The fact refines an existing memory (same topic, no contradiction) ->
    replace the old text so the memory stays current.
``DELETE``
    The fact contradicts an existing memory ("I use MySQL" -> "We migrated to
    Postgres") -> remove the outdated memory and insert the new one.
``SKIP``
    The fact duplicates an existing memory -> do nothing.

Decision order (per candidate, best similarity first):

1. Exact normalized text, or cosine >= ``dedup_threshold`` -> SKIP.
2. A same-category term conflict (see :data:`CONFLICT_GROUPS`) plus either a
   replacement marker ("migrated to ...") or cosine >=
   ``contradiction_similarity`` -> DELETE the outdated memory and store the
   new fact (or keep an equivalent one that already exists).
3. Similarity >= ``update_threshold`` and neither fact is contained in the
   other (token Jaccard < ``skip_jaccard``) -> UPDATE.
4. Otherwise -> ADD.

The engine is deterministic and works fully offline. A custom ``decider``
callable can be supplied to delegate the final choice to an LLM.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import lru_cache
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .extractor import ExtractedFact, _normalize
from .store import (
    DEFAULT_NAMESPACE,
    MemoryRecord,
    MemoryStore,
    cosine_similarity,
    validate_namespace,
)

__all__ = [
    "CONFLICT_GROUPS",
    "Action",
    "ConflictResolver",
    "Resolution",
    "ResolutionConfig",
    "find_conflict_group",
    "has_replacement_marker",
    "token_jaccard",
]

_WORD_RE = re.compile(r"[a-z0-9]+")


class Action(str, Enum):
    """What the resolver decided to do with a fact."""

    ADD = "ADD"
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    SKIP = "SKIP"


#: Mutually exclusive term groups. Two memories that mention *different* terms
#: from the same group are in conflict; the newer one wins.
CONFLICT_GROUPS: dict[str, tuple[str, ...]] = {
    "database": ("mysql", "postgres", "postgresql", "sqlite", "mongodb", "mongo", "oracle", "dynamodb", "cockroachdb"),
    "language": ("python", "javascript", "typescript", "golang", "rust", "java", "kotlin", "ruby", "php", "csharp", "swift"),
    "cloud": ("aws", "gcp", "azure", "fly.io", "render", "heroku", "digitalocean", "cloudflare"),
    "frontend": ("react", "vue", "angular", "svelte", "solid", "htmx"),
    "os": ("macos", "mac", "linux", "windows", "ubuntu", "debian", "fedora"),
    "package_manager": ("npm", "pnpm", "yarn", "bun", "poetry", "pip", "uv", "cargo"),
    "messaging": ("slack", "teams", "discord", "telegram", "whatsapp"),
    "theme": ("dark mode", "light mode", "dark theme", "light theme"),
    "unit_system": ("metric", "imperial"),
    "week_start": ("monday", "sunday"),
}

#: Phrasings that imply the old thing was replaced.
_REPLACEMENT_MARKERS = ("migrat", "switch", "moved to", "moving to", "went with", "settled on", "instead of", "no longer")

#: Mutually exclusive *deployment scopes*. Two facts that live in different
#: scopes (dev vs prod, cloud vs edge, staging vs production) are about
#: different things even when they name the same technology group, so they
#: coexist instead of overwriting each other.
SCOPE_GROUPS: dict[str, tuple[str, ...]] = {
    "environment": ("dev", "development", "local", "prod", "production", "staging", "stage", "test", "testing", "qa", "preview"),
    "edge": ("edge", "cloud", "on-prem", "on premise", "onprem", "hybrid"),
    "runtime": ("browser", "server", "worker", "mobile", "desktop", "cli"),
}

@dataclass
class ResolutionConfig:
    """Tunable thresholds for the resolver."""

    top_k: int = 4
    dedup_threshold: float = 0.90
    update_threshold: float = 0.55
    contradiction_similarity: float = 0.60
    skip_jaccard: float = 0.75
    max_metadata_keys: int = 32


#: Single-word terms are matched with a set lookup (cheap); only multi-word or
#: punctuated terms ("dark mode", "fly.io", "on-prem") keep a regex.
_SINGLE_TOKEN = re.compile(r"[a-z0-9]+")
_Compiled = tuple[frozenset[str], tuple[tuple[str, re.Pattern[str]], ...]]


def _compile_terms(terms: tuple[str, ...]) -> _Compiled:
    single = frozenset(term for term in terms if _SINGLE_TOKEN.fullmatch(term))
    phrases = tuple(
        (term, re.compile(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])"))
        for term in terms
        if term not in single
    )
    return single, phrases


_CONFLICT_COMPILED: dict[str, _Compiled] = {
    group: _compile_terms(terms) for group, terms in CONFLICT_GROUPS.items()
}
_SCOPE_COMPILED: dict[str, _Compiled] = {
    group: _compile_terms(terms) for group, terms in SCOPE_GROUPS.items()
}
_CONFLICT_ORDER: tuple[str, ...] = tuple(CONFLICT_GROUPS)


@lru_cache(maxsize=4096)
def _norm_terms(text: str) -> frozenset[str]:
    return frozenset(_WORD_RE.findall(text.lower()))


def token_jaccard(a: str, b: str) -> float:
    """Jaccard overlap of the token sets of two texts."""
    tokens_a = _norm_terms(a)
    tokens_b = _norm_terms(b)
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def _terms_in(tokens: frozenset[str], lowered: str, compiled: _Compiled) -> frozenset[str]:
    single, phrases = compiled
    found = tokens & single
    if phrases:
        found = found | {term for term, pattern in phrases if pattern.search(lowered)}
    return frozenset(found)


def _target_terms_in(
    tokens: frozenset[str], lowered: str, compiled: _Compiled
) -> frozenset[str]:
    """Terms the text is committing to.

    "We migrated from MySQL to Postgres" mentions two database terms but is
    really about Postgres, so when a replacement marker with "to" is present
    only the terms after the last " to " count.
    """
    terms = _terms_in(tokens, lowered, compiled)
    if (
        len(terms) > 1
        and " to " in lowered
        and any(marker in lowered for marker in _REPLACEMENT_MARKERS)
    ):
        tail = lowered.rsplit(" to ", 1)[1]
        target = _terms_in(frozenset(_WORD_RE.findall(tail)), tail, compiled)
        if target:
            return target
    return terms


@lru_cache(maxsize=4096)
def _conflict_signature(
    text: str,
) -> tuple[tuple[frozenset[str], ...], tuple[frozenset[str], ...]]:
    """``(terms mentioned, terms committed to)`` per conflict group, cached.

    Conflict scanning compares one new fact against every stored text, so the
    same text is analysed repeatedly; the cache turns that into one pass.
    """
    lowered = text.lower()
    tokens = frozenset(_WORD_RE.findall(lowered))
    mentioned = tuple(
        _terms_in(tokens, lowered, _CONFLICT_COMPILED[group]) for group in _CONFLICT_ORDER
    )
    committed = tuple(
        _target_terms_in(tokens, lowered, _CONFLICT_COMPILED[group]) for group in _CONFLICT_ORDER
    )
    return mentioned, committed


@lru_cache(maxsize=4096)
def _scope_signature(text: str) -> tuple[frozenset[str], ...]:
    lowered = text.lower()
    tokens = frozenset(_WORD_RE.findall(lowered))
    return tuple(
        _terms_in(tokens, lowered, compiled) for compiled in _SCOPE_COMPILED.values()
    )


def find_conflict_group(old_text: str, new_text: str) -> str | None:
    """Return the conflict group where the two texts pick different options.

    Example: ``("I use MySQL", "We migrated to Postgres")`` -> ``"database"``.
    Returns ``None`` when they agree, cover different groups, or one is silent.
    """
    old_terms, _ = _conflict_signature(old_text)
    _, new_terms = _conflict_signature(new_text)
    for index, group in enumerate(_CONFLICT_ORDER):
        if old_terms[index] and new_terms[index] and old_terms[index].isdisjoint(new_terms[index]):
            return group
    return None


def has_replacement_marker(text: str) -> bool:
    """True when the text states that something was replaced."""
    lowered = text.lower()
    return any(marker in lowered for marker in _REPLACEMENT_MARKERS)


def scopes_differ(text_a: str, text_b: str) -> bool:
    """True when two facts name different members of the same scope group.

    Examples: ``("MySQL in dev", "Postgres in prod")`` -> True,
    ``("API on the edge", "API in the cloud")`` -> True,
    ``("staging server on AWS", "staging server on AWS in EU")`` -> False.
    Scope differences mean the facts are not alternatives, so the resolver
    never overwrites one with the other.
    """
    for terms_a, terms_b in zip(_scope_signature(text_a), _scope_signature(text_b)):
        if terms_a and terms_b and terms_a.isdisjoint(terms_b):
            return True
    return False


@dataclass
class Resolution:
    """The resolver's decision for one fact, plus what applying it produced."""

    action: Action
    fact: ExtractedFact
    reason: str
    memory_id: str | None = None
    result_id: str | None = None
    removed_ids: list[str] = field(default_factory=list)
    candidates: list[tuple[MemoryRecord, float]] = field(default_factory=list)
    namespace: str = DEFAULT_NAMESPACE
    superseded_by: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "action": self.action.value,
            "fact": self.fact.model_dump(),
            "reason": self.reason,
            "namespace": self.namespace,
            "memory_id": self.memory_id,
            "result_id": self.result_id,
            "removed_ids": self.removed_ids,
            "superseded_by": self.superseded_by,
        }
        if self.result_id:
            payload["record_id"] = self.result_id
        return payload


Decider = Callable[[ExtractedFact, list[tuple[MemoryRecord, float]]], Resolution | None]


class ConflictResolver:
    """Decide ADD / UPDATE / DELETE / SKIP for each incoming fact."""

    def __init__(
        self,
        store: MemoryStore,
        config: ResolutionConfig | None = None,
        decider: Decider | None = None,
    ) -> None:
        self.store = store
        self.config = config or ResolutionConfig()
        self.decider = decider

    # --------------------------------------------------------------- deciding
    def find_candidates(
        self, fact: ExtractedFact, namespace: str = DEFAULT_NAMESPACE
    ) -> list[tuple[MemoryRecord, float]]:
        """Memories in ``namespace`` worth considering for ``fact``, with similarity.

        Candidates come from three sources so that neither paraphrases nor
        technology changes are missed: semantic top-K, FTS5 keyword hits, and
        every memory that mentions a *conflicting* option of a known term
        group (e.g. an existing MySQL memory when the fact says Postgres).
        """
        namespace = validate_namespace(namespace)
        query_embedding = self.store.embedder.embed([fact.text])[0]
        pairs: dict[str, tuple[MemoryRecord, float]] = {}

        def add(record: MemoryRecord) -> None:
            if record.id in pairs or record.embedding is None:
                return
            pairs[record.id] = (record, cosine_similarity(query_embedding, record.embedding))

        # Reuse the embedding computed above: ``vector_search`` would otherwise
        # embed the same text a second time (a paid API call for some providers).
        for record, _ in self.store.vector_search(
            query_embedding=query_embedding, limit=self.config.top_k, namespace=namespace
        ):
            add(record)
        for record, _ in self.store.keyword_search(
            fact.text, limit=self.config.top_k, namespace=namespace
        ):
            add(record)
        # Scan every text (not just the newest 1000) for contradicting options.
        # Only ids that actually conflict are materialized, so this stays cheap
        # even in large namespaces.
        conflict_ids = [
            memory_id
            for memory_id, text in self.store.iter_memory_texts(namespace=namespace)
            if memory_id not in pairs and find_conflict_group(text, fact.text) is not None
        ]
        for memory_id, record in self.store.get_many(conflict_ids, namespace=namespace).items():
            if record.id not in pairs:
                add(record)

        return sorted(pairs.values(), key=lambda pair: pair[1], reverse=True)

    def resolve(self, fact: ExtractedFact, namespace: str = DEFAULT_NAMESPACE) -> Resolution:
        """Decide what to do with ``fact`` without mutating the store."""
        namespace = validate_namespace(namespace)
        resolution = self._resolve(fact, namespace)
        resolution.namespace = namespace
        return resolution

    def _resolve(self, fact: ExtractedFact, namespace: str) -> Resolution:
        fact = ExtractedFact(text=_normalize(fact.text), category=fact.category, confidence=fact.confidence)
        candidates = self.find_candidates(fact, namespace=namespace)
        fact_norm = _normalize(fact.text).lower()

        # 1. Exact duplicate (may coexist with a stale contradictory memory).
        duplicate: MemoryRecord | None = next(
            (record for record, _ in candidates if _normalize(record.text).lower() == fact_norm),
            None,
        )

        # 1b. Scoped facts coexist: candidates that live in a different scope
        #     (dev vs prod, edge vs cloud, ...) are not alternatives and are
        #     excluded from dedup, update and contradiction decisions.
        compatible = [
            (record, similarity)
            for record, similarity in candidates
            if not scopes_differ(record.text, fact.text)
        ]

        # 2. Contradiction -> supersede the outdated memory with lineage.
        #    A replacement marker ("migrated to ...") is enough to act even
        #    when the wording differs so much that cosine similarity is low;
        #    otherwise the memories must be clearly about the same thing.
        replacement = has_replacement_marker(fact.text)
        contradictions: list[tuple[MemoryRecord, float]] = []
        for record, similarity in compatible:
            if duplicate is not None and record.id == duplicate.id:
                continue
            if similarity < self.config.contradiction_similarity and not replacement:
                continue
            if find_conflict_group(record.text, fact.text) is None:
                continue
            contradictions.append((record, similarity))
        if contradictions:
            removed = [record.id for record, _ in contradictions]
            primary_id = duplicate.id if duplicate is not None else contradictions[0][0].id
            return Resolution(
                Action.DELETE,
                fact,
                f"contradicts {len(removed)} existing memory(ies); new fact supersedes them",
                primary_id,
                removed_ids=removed,
                candidates=candidates,
            )

        # 3. Exact duplicate -> nothing to write.
        if duplicate is not None:
            return Resolution(
                Action.SKIP, fact, "exact duplicate of existing memory", duplicate.id, candidates=candidates
            )

        # 4. Duplicate by similarity.
        if compatible:
            best, similarity = compatible[0]
            if similarity >= self.config.dedup_threshold:
                return Resolution(
                    Action.SKIP,
                    fact,
                    f"near-duplicate of existing memory (similarity {similarity:.2f})",
                    best.id,
                    candidates=candidates,
                )

        # 5. External decider (e.g. an LLM) can override the heuristic below.
        if self.decider is not None:
            decided = self.decider(fact, candidates)
            if decided is not None:
                decided.candidates = candidates
                return decided

        # 6. Refinement of an existing memory -> update in place.
        for record, similarity in compatible:
            if similarity < self.config.update_threshold:
                continue
            if token_jaccard(record.text, fact.text) >= self.config.skip_jaccard:
                return Resolution(
                    Action.SKIP,
                    fact,
                    f"existing memory already covers this fact (similarity {similarity:.2f})",
                    record.id,
                    candidates=candidates,
                )
            return Resolution(
                Action.UPDATE,
                fact,
                f"refines existing memory (similarity {similarity:.2f})",
                record.id,
                candidates=candidates,
            )

        # 6. Nothing similar enough -> new memory.
        if candidates and not compatible:
            return Resolution(
                Action.ADD,
                fact,
                "existing memories cover other scopes only; keeping both",
                candidates=candidates,
            )
        return Resolution(Action.ADD, fact, "no similar memory found", candidates=candidates)

    # --------------------------------------------------------------- applying
    def apply(
        self,
        fact: ExtractedFact,
        metadata: dict[str, Any] | None = None,
        namespace: str = DEFAULT_NAMESPACE,
    ) -> tuple[Resolution, MemoryRecord | None]:
        """Resolve ``fact`` and perform the resulting store operation in ``namespace``."""
        namespace = validate_namespace(namespace)
        resolution = self.resolve(fact, namespace=namespace)
        resolution.candidates = resolution.candidates[: self.config.top_k]
        metadata = self._clean_metadata(metadata)
        metadata.setdefault("category", fact.category)
        metadata.setdefault("confidence", round(fact.confidence, 3))

        if resolution.action is Action.ADD:
            record = self.store.add(fact.text, metadata, namespace=namespace)
            resolution.result_id = record.id
            return resolution, record

        if resolution.action is Action.UPDATE and resolution.memory_id:
            existing = self.store.get(resolution.memory_id, namespace=namespace)
            merged = dict(existing.metadata) if existing else {}
            merged.update(metadata)
            record = self.store.update(
                resolution.memory_id, text=fact.text, metadata=merged, namespace=namespace
            )
            resolution.result_id = record.id if record else None
            return resolution, record

        if resolution.action is Action.DELETE:
            removed = set(resolution.removed_ids)
            if removed:
                # Recorded on the replacement so the chain is visible in reads.
                metadata.setdefault("supersedes", sorted(removed))
            # When the fact duplicates a surviving memory, supersede only the
            # stale contradictions and keep that record instead of inserting twice.
            record: MemoryRecord | None = None
            superseded: list[str] = []
            if resolution.memory_id and resolution.memory_id not in removed:
                surviving = self.store.get(resolution.memory_id, namespace=namespace)
                if surviving is not None and _normalize(surviving.text).lower() == _normalize(fact.text).lower():
                    record = surviving
                    superseded = self.store.supersede(
                        resolution.removed_ids,
                        record.id,
                        namespace=namespace,
                        reason=resolution.reason,
                    )
            if record is None:
                # Atomic add + supersede: the new fact and its lineage land
                # together, so no failure can leave a gap between them.
                record, superseded = self.store.replace(
                    resolution.removed_ids,
                    fact.text,
                    metadata,
                    namespace=namespace,
                    reason=resolution.reason,
                )
            resolution.removed_ids = superseded
            resolution.superseded_by = record.id
            resolution.result_id = record.id
            return resolution, record

        # SKIP: nothing to write, return the memory it duplicates.
        existing = (
            self.store.get(resolution.memory_id, namespace=namespace)
            if resolution.memory_id
            else None
        )
        resolution.result_id = resolution.memory_id
        return resolution, existing

    def _clean_metadata(self, metadata: dict[str, Any] | None) -> dict[str, Any]:
        if not metadata:
            return {}
        cleaned = {str(key): value for key, value in metadata.items() if value is not None}
        if len(cleaned) > self.config.max_metadata_keys:
            raise ValueError(f"metadata supports at most {self.config.max_metadata_keys} keys")
        return cleaned

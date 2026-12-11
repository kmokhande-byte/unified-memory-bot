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
    "is_retraction",
    "merge_attributes",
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
_REPLACEMENT_MARKERS = ("migrat", "switch", "moved to", "moving to", "went with", "settled on", "instead of")

#: Retraction patterns: the fact states that something stopped being true or
#: was cancelled. The mentioned item must be *removed or superseded*, never
#: stored as a new active fact (an "I no longer use MongoDB" memory is stale
#: the moment it is written).
_RETRACTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern) for pattern in (
        r"\bno longer\b",
        r"\b(?:don'?t|do not|stopped|no more)\b.*\b(?:use|using|used)\b",
        r"\bnot\b.*\banymore\b",
        r"\b(?:cancel(?:l)?(?:ed)?|discontinued?|decommission(?:ed)?|retir(?:e|ed|ing)|removed?|uninstalled?|dropped?)\b",
    )
)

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


def conflicting_option_terms(text: str) -> list[str]:
    """Terms of each conflict group ``text`` commits to, minus its own terms.

    A stored memory can only contradict ``text`` when it mentions one of these
    alternatives: the conflict check needs both texts to pick *different*
    options of the same group. This turns "scan every memory" into an indexed
    lookup, and returns nothing at all for the common case (a text that names
    no conflict group can never contradict anything in that group).
    """
    _, committed = _conflict_signature(text)
    terms: list[str] = []
    for group, chosen in zip(_CONFLICT_ORDER, committed, strict=True):
        if chosen:
            terms.extend(term for term in CONFLICT_GROUPS[group] if term not in chosen)
    return terms


def has_replacement_marker(text: str) -> bool:
    """True when the text states that something was replaced."""
    lowered = text.lower()
    return any(marker in lowered for marker in _REPLACEMENT_MARKERS)


#: Word characters for identifier extraction (keeps case: camelCase names).
_WORD_RE = re.compile(r"[A-Za-z0-9_.\-/]+")


def _identifiers_differ(text_a: str, text_b: str) -> bool:
    """True when the two texts contain differing code-like identifiers.

    Tokens that mix letters with digits or internal capitals/underscores
    (``v2.3``, ``ERR-0412``, ``user_id_42``, ``getUserId``) act as entity
    keys: two facts that mention different such tokens are about different
    things even when every other word matches.
    """
    id_a = {token for token in _WORD_RE.findall(text_a or "") if _looks_like_identifier(token)}
    id_b = {token for token in _WORD_RE.findall(text_b or "") if _looks_like_identifier(token)}
    if not id_a or not id_b:
        return False
    return id_a != id_b


def _looks_like_identifier(token: str) -> bool:
    letters = sum(ch.isalpha() for ch in token)
    digits = sum(ch.isdigit() for ch in token)
    if digits and (letters or "." in token or "-" in token):
        return True
    # Mixed-case names (getUserId, userId) act as identifiers; ALL-CAPS
    # acronyms (AWS, API) and plain words do not.
    if letters > 0 and "_" in token:
        return True
    has_upper = any(ch.isupper() for ch in token[1:])
    has_lower = any(ch.islower() for ch in token)
    return letters > 0 and has_upper and has_lower


#: Common words that often start a sentence; never treated as entity names.
_STOPWORD_CAPS = frozenset(
    "the a an this that these those it its i we you they he she my our your their in on at for with of to and but if when while please could would should do does did is are was were be been have has had not no yes ok okay sure thanks hello hey hi also now then there here what which who how why".split()
)


def _proper_names(text: str) -> set[str]:
    """Capitalized tokens that are not sentence starters or known stopwords.

    "Alice prefers Vim" -> {"Alice", "Vim"}; used to keep facts about
    *different entities* ("Bob prefers Vim") from overwriting each other.
    """
    names: set[str] = set()
    for sentence in re.split(r"[.!?\n]", text or ""):
        for index, token in enumerate(_WORD_RE.findall(sentence)):
            if index > 0 and token[:1].isupper() and token[1:].islower() and token.lower() not in _STOPWORD_CAPS:
                names.add(token)
    return names


def _entities_differ(text_a: str, text_b: str) -> bool:
    """True when the two texts have different sentence-initial subjects.

    "Alice prefers Vim" vs "Bob prefers Vim": both mention Vim, but the
    *subjects* differ, so the facts are about different entities. Only the
    leading proper noun is compared - shared objects must not fuse entities.
    """
    subjects_a, subjects_b = _subject_names(text_a), _subject_names(text_b)
    if not subjects_a or not subjects_b:
        return False
    return subjects_a.isdisjoint(subjects_b)


def _subject_names(text: str) -> set[str]:
    """Sentence-initial proper nouns of ``text`` (the fact's subject)."""
    subjects: set[str] = set()
    for sentence in re.split(r"[.!?\n]", text or ""):
        tokens = _WORD_RE.findall(sentence)
        if not tokens:
            continue
        token = tokens[0]
        if (
            token[:1].isupper()
            and token[1:].islower()
            and token.lower() not in _STOPWORD_CAPS
        ):
            subjects.add(token.lower())
    return subjects


def _subject_differs(text_a: str, text_b: str) -> bool:
    """Different entity OR different code-like identifier -> separate facts."""
    return _identifiers_differ(text_a, text_b) or _entities_differ(text_a, text_b)


def is_retraction(text: str) -> bool:
    """True when the fact retracts or cancels something previously true.

    Examples: "I no longer use MongoDB", "Cancel the Monday deploy",
    "We discontinued the legacy API". A retraction must never be stored as a
    new *active* fact - the item it mentions should be superseded or deleted
    instead, otherwise the store keeps both the stale fact and its negation.
    """
    lowered = (text or "").lower()
    return any(pattern.search(lowered) for pattern in _RETRACTION_PATTERNS)


#: Attributes that hang off the same entity without competing: updating one
#: must not erase the others ("Alice moved to Paris" should keep "likes tea").
_ATTRIBUTE_MARKERS = (
    "prefers", "likes", "loves", "hates", "enjoys", "uses", "favorite",
    "favourite", "role", "works as", "timezone", "speaks",
)


def _attribute_topics(text: str) -> frozenset[str]:
    """Content tokens of the *attribute predicates* in ``text`` (may be empty)."""
    lowered = (text or "").lower()
    topics: set[str] = set()
    for marker in _ATTRIBUTE_MARKERS:
        index = lowered.find(marker)
        if index == -1:
            continue
        tail = lowered[index + len(marker):]
        topics.update(_WORD_RE.findall(tail))
    return frozenset(topics)


def merge_attributes(old_text: str, new_text: str) -> bool:
    """True when ``new_text`` and ``old_text`` touch different attributes.

    Used to protect unrelated attributes of the same entity: if the old fact
    says "Alice likes tea" and the new one says "Alice lives in Paris", the
    new fact refines *location* only, so the resolver updates in place rather
    than discarding the preference - and an UPDATE merges texts instead of
    replacing them.
    """
    old_topics = _attribute_topics(old_text)
    new_topics = _attribute_topics(new_text)
    if not old_topics or not new_topics:
        return False
    return old_topics.isdisjoint(new_topics)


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
    retraction: bool = False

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
        # Contradicting options, found through the FTS index rather than a scan
        # of the whole namespace: only memories that mention an alternative
        # term of a group the fact commits to can conflict (same rule the scan
        # applied), and each candidate is still confirmed by the authoritative
        # check below before it is used.
        conflict_ids = [
            memory_id
            for memory_id in self.store.memory_ids_with_any_term(
                conflicting_option_terms(fact.text), namespace=namespace
            )
            if memory_id not in pairs
        ]
        for memory_id, record in self.store.get_many(conflict_ids, namespace=namespace).items():
            if record.id not in pairs and find_conflict_group(record.text, fact.text) is not None:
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
        retraction = is_retraction(fact.text)
        contradictions: list[tuple[MemoryRecord, float]] = []
        for record, similarity in compatible:
            if duplicate is not None and record.id == duplicate.id:
                continue
            # A retraction acts on the item it names even when cosine
            # similarity is low ("Cancel the deploy at noon" vs "Deploy at
            # noon is scheduled") - the marker alone is the signal.
            if similarity < self.config.contradiction_similarity and not (replacement or retraction):
                continue
            if retraction:
                # A retraction only removes memories about the *same item*;
                # require a shared conflict term or a shared topical token
                # ("no longer use MongoDB" must not delete unrelated facts).
                shares_topic = find_conflict_group(record.text, fact.text) is not None
                if not shares_topic:
                    item_tokens = set(_WORD_RE.findall(fact.text.lower()))
                    record_tokens = set(_WORD_RE.findall(record.text.lower()))
                    item_tokens -= {"no", "longer", "not", "anymore", "cancel", "cancelled", "stop", "stopped", "using", "use", "used", "don", "the", "i", "we"}
                    if not (item_tokens & record_tokens):
                        continue
            elif replacement:
                # "I switched my database to Postgres" replaces any prior
                # statement about the same topic: linked either by a shared
                # conflict group (MySQL vs Postgres) or by shared topical
                # tokens once the old option is gone from the wording.
                old_tokens = set(_WORD_RE.findall(record.text.lower()))
                new_tokens = set(_WORD_RE.findall(fact.text.lower()))
                if find_conflict_group(record.text, fact.text) is None and not (old_tokens & new_tokens):
                    continue
            elif find_conflict_group(record.text, fact.text) is None:
                continue
            contradictions.append((record, similarity))
        if contradictions:
            removed = [record.id for record, _ in contradictions]
            primary_id = duplicate.id if duplicate is not None else contradictions[0][0].id
            reason = (
                "retraction: existing memory contradicts a 'no longer true' statement"
                if retraction
                else f"contradicts {len(removed)} existing memory(ies); new fact supersedes them"
            )
            return Resolution(
                Action.DELETE,
                fact,
                reason,
                primary_id,
                removed_ids=removed,
                candidates=candidates,
                retraction=retraction,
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
                # Identifiers are identity: "ticket ERR-0412" and "ERR-0413",
                # "v2.3" and "v2.4" name different things even when the rest
                # of the sentence is identical. Never merge when a code-like
                # token differs (case-sensitive: camelCase/snake_case names).
                if _subject_differs(best.text, fact.text):
                    return Resolution(
                        Action.ADD,
                        fact,
                        "differs only by an identifier; storing as a separate memory",
                        candidates=candidates,
                    )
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
            # Different subject (person, ticket id, version): refine paths
            # below would overwrite one entity with another.
            if _subject_differs(record.text, fact.text):
                return Resolution(
                    Action.ADD,
                    fact,
                    "names a different subject than a similar memory; storing separately",
                    candidates=candidates,
                )
            if token_jaccard(record.text, fact.text) >= self.config.skip_jaccard:
                return Resolution(
                    Action.SKIP,
                    fact,
                    f"existing memory already covers this fact (similarity {similarity:.2f})",
                    record.id,
                    candidates=candidates,
                )
            # Same entity, different attribute ("Alice lives in Paris" vs
            # "Alice likes tea"): update in place, and `apply` merges the
            # texts so the old attribute is not wiped.
            if merge_attributes(record.text, fact.text):
                return Resolution(
                    Action.UPDATE,
                    fact,
                    f"adds a new attribute of the same entity (similarity {similarity:.2f}); merging texts",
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
            # When the new fact adds a *different attribute* of the same
            # entity, keep the old text too, or the update would erase it
            # ("Alice lives in Paris" must not delete "likes tea").
            if existing is not None and merge_attributes(existing.text, fact.text):
                new_text = f"{existing.text.rstrip('.')}. {fact.text}"
            else:
                new_text = fact.text
            record = self.store.update(
                resolution.memory_id, text=new_text, metadata=merged, namespace=namespace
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
                if resolution.retraction and not has_replacement_marker(fact.text):
                    # A pure retraction ("I no longer use MongoDB") is not a
                    # fact worth keeping: log the stale memories in lineage
                    # and leave nothing active rather than storing a negation.
                    record = None
                    superseded = self._retract_only(resolution, namespace)
                else:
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
            resolution.superseded_by = record.id if record else None
            resolution.result_id = record.id if record else None
            return resolution, record

        # SKIP: nothing to write, return the memory it duplicates.
        existing = (
            self.store.get(resolution.memory_id, namespace=namespace)
            if resolution.memory_id
            else None
        )
        resolution.result_id = resolution.memory_id
        return resolution, existing

    def _retract_only(self, resolution: Resolution, namespace: str) -> list[str]:
        """Remove retracted memories, keeping lineage with no replacement."""
        return self.store.supersede(
            resolution.removed_ids,
            "",
            namespace=namespace,
            reason=f"retracted: {resolution.reason}",
        )

    def _clean_metadata(self, metadata: dict[str, Any] | None) -> dict[str, Any]:
        if not metadata:
            return {}
        cleaned = {str(key): value for key, value in metadata.items() if value is not None}
        if len(cleaned) > self.config.max_metadata_keys:
            raise ValueError(f"metadata supports at most {self.config.max_metadata_keys} keys")
        return cleaned

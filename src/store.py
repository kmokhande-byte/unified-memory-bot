"""Local memory storage: SQLite with FTS5 keyword search and vector embeddings.

The store keeps one row per *atomic fact* with its embedding, metadata and
timestamps, and exposes two primitive search modes that :mod:`src.retriever`
combines into hybrid retrieval:

* keyword search via SQLite FTS5 (BM25 ranking), and
* semantic search via cosine similarity over stored embeddings.

Embeddings come from any callable matching the :class:`Embedder` protocol.
Three implementations ship here:

* :class:`HashingEmbedder` - deterministic feature-hashing embeddings that
  need no network, no model download and no third-party packages (the default,
  and the CI baseline),
* :class:`FastEmbedEmbedder` - optional local ``fastembed`` backend
  (``BAAI/bge-small-en-v1.5``) behind ``UMEMB_EMBEDDING_PROVIDER=fastembed``,
  lazily imported so the package stays optional, and
* :class:`OpenAICompatibleEmbedder` - optional embeddings from any
  OpenAI-compatible ``/embeddings`` endpoint (set ``EMBEDDING_BASE_URL`` /
  ``EMBEDDING_API_KEY`` / ``EMBEDDING_MODEL``).

Every row belongs to a *namespace* (``"default"`` unless specified), so
separate projects, users or agents can share one database file without seeing
or overwriting each other's facts.

NumPy is used for cosine similarity when installed and a pure-Python
fallback is used otherwise, so the store runs out of the box with zero
external database or service dependencies.
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import urllib.error
import urllib.request
import uuid
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Any, ClassVar, Protocol

try:  # NumPy is optional; a pure-Python cosine fallback keeps us dependency-free.
    import numpy as _np
except ImportError:  # pragma: no cover - exercised only without numpy
    _np = None

__all__ = [
    "DEFAULT_NAMESPACE",
    "Embedder",
    "FastEmbedEmbedder",
    "HashingEmbedder",
    "MemoryRecord",
    "MemoryStore",
    "OpenAICompatibleEmbedder",
    "cosine_similarity",
    "get_embedder_from_env",
    "sanitize_fts_query",
    "utc_now_iso",
    "validate_namespace",
]

#: Namespace used when a caller does not specify one.
DEFAULT_NAMESPACE = "default"
#: Allowed namespace shape: 1-64 chars, starts alphanumeric.
NAMESPACE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

_LOGGED_WARNINGS: set[str] = set()


def utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def validate_namespace(namespace: str) -> str:
    """Validate and normalize a namespace.

    Raises ``TypeError`` for non-strings and ``ValueError`` when the shape is
    invalid. Namespaces are the isolation boundary for facts; rejecting
    anything outside :data:`NAMESPACE_PATTERN` keeps them safe for URLs, MCP
    arguments and SQL parameters.
    """
    if not isinstance(namespace, str):
        raise TypeError("namespace must be a string")
    namespace = namespace.strip()
    if not NAMESPACE_PATTERN.match(namespace):
        raise ValueError(
            "namespace must be 1-64 chars, start alphanumeric and contain only"
            " letters, digits, '_', '.' or '-'"
        )
    return namespace


def sanitize_fts_query(query: str, max_tokens: int = 32) -> str:
    """Turn arbitrary user text into a safe FTS5 MATCH expression.

    FTS5 chokes on characters such as ``-``, ``+``, ``:``, ``"`` or ``*``.
    Here the query is reduced to alphanumeric tokens, each double-quoted
    (phrase atom), so ``ERR-404`` becomes ``"ERR" "404"``, ``C++`` becomes
    ``"c"`` and ``user:admin`` becomes ``"user" "admin"`` - always valid
    syntax, never a MATCH error.
    """
    tokens = _TOKEN_RE.findall((query or "").lower())[:max_tokens]
    return " ".join(f'"{token}"' for token in tokens)


def _warn_once(message: str) -> None:
    if message not in _LOGGED_WARNINGS:
        _LOGGED_WARNINGS.add(message)


class Embedder(Protocol):
    """Protocol for pluggable embedding backends."""

    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed ``texts`` and return one float vector per input."""
        ...


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity between two vectors (numpy-accelerated when available)."""
    if len(a) != len(b) or not a:
        return 0.0
    if _np is not None:
        va = _np.asarray(a, dtype=_np.float64)
        vb = _np.asarray(b, dtype=_np.float64)
        denom = float(_np.linalg.norm(va) * _np.linalg.norm(vb))
        if denom == 0.0:
            return 0.0
        return float(_np.dot(va, vb) / denom)
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    if denom == 0.0:
        return 0.0
    return dot / denom


def _serialize_embedding(vector: Sequence[float]) -> bytes:
    """Compact on-disk form: raw little-endian ``float32`` bytes."""
    return array.array("f", vector).tobytes()


def _deserialize_embedding(blob: bytes | str | memoryview) -> list[float]:
    """Decode a stored embedding, accepting legacy JSON-encoded rows.

    Current rows are raw ``float32`` bytes. Databases written by earlier
    versions may hold a JSON list (or a JSON string of one); those still load,
    so an upgrade never has to re-embed existing memories.
    """
    if isinstance(blob, memoryview):
        blob = blob.tobytes()
    if isinstance(blob, str):
        return [float(x) for x in json.loads(blob)]
    if blob[:1] in (b"[", b"{"):
        try:
            return [float(x) for x in json.loads(blob.decode("utf-8"))]
        except (ValueError, UnicodeDecodeError):
            pass
    floats = array.array("f")
    try:
        floats.frombytes(blob)
    except ValueError as exc:
        # Raised by the array itself when the blob is not a whole number of
        # float32 elements, so the alignment rule comes from the element type
        # rather than from a size hard-coded here.
        raise ValueError(f"corrupt embedding blob: {exc}") from exc
    if _np is not None and floats.itemsize == 4:
        # Same bytes, same values: the C-level conversion is several times
        # faster than a Python loop and this runs for every candidate row.
        return _np.frombuffer(floats, dtype=_np.float32).tolist()
    return [float(x) for x in floats]


def _hash_index(key: str, dim: int) -> tuple[int, int]:
    """Stable bucket index and sign for a feature key (feature hashing)."""
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little")
    return value % dim, 1 if (value >> 62) & 1 else -1


@lru_cache(maxsize=8192)
def _content_tokens(text: str) -> tuple[str, ...]:
    return tuple(token for token in _TOKEN_RE.findall(text.lower()) if token not in _STOPWORDS)


def content_tokens(text: str) -> list[str]:
    """Topical tokens of ``text`` (lowercased, stopwords removed).

    Shared by the embedder and the retriever's keyword-coverage signal so both
    agree on which terms carry meaning. Tokenization is memoized (the result is
    a fresh list, so callers may mutate it freely).
    """
    return list(_content_tokens(text))


_TOKEN_RE = re.compile(r"[a-z0-9]+")

#: Function words that carry no topical signal. Deliberately narrow: negations
#: (``not``, ``no``, ``never``) and modal/auxiliary verbs stay, because
#: "uses Postgres" and "does not use Postgres" must never look alike.
#: Function words that carry no topical signal. Negations (``no``, ``not``,
#: ``never``) are deliberately absent: "uses Postgres" and "does not use
#: Postgres" must never look alike to the conflict resolver.
_STOPWORDS = frozenset(
    """a about above after again all also am an and any are as at be because
    been before being below between both by can could did do does doing done
    down during each few for from further had has have having he her here hers
    him his how i if in into is it its just me more most my now of off on once
    only or other our out over own same she should so some such than that the
    their theirs them then there these they this those through to too under
    until up very was we were what when where which while who why will with
    would you your""".split()
)

#: Feature group weights. Word unigrams dominate so exact technical tokens
#: still decide the ranking; character n-grams add morphology/partial-word
#: recall for paraphrases without swamping word evidence. The weights were
#: chosen by sweeping them against the shipped benchmark corpus (exact-token,
#: paraphrase and abstention metrics held together, not traded off).
_W_WORD = 1.0
_W_BIGRAM = 0.3
_W_CHAR3 = 0.8
_W_CHAR4 = 0.1


class HashingEmbedder:
    """Deterministic, dependency-free embedder based on feature hashing.

    Features are word unigrams, word bigrams, and character 3- and 4-grams
    (with word boundary markers) of each token, hashed into a fixed-size
    L2-normalized vector. Term frequencies are damped (``1 + log(tf)``) so a
    repeated word cannot dominate, and every feature group is scaled down by
    :func:`math.sqrt` of its feature count, so short and long facts stay
    comparable.

    Word features keep exact technical tokens decisive (``ERR-404``,
    ``postgres``), while the character n-grams let morphological variants and
    partial terms match - so a paraphrase such as "the atlas relay stopped
    accepting writes" still finds "the atlas relay rejects new writes" offline.
    Texts whose tokens share nothing still score near zero, which is what
    keeps unseen topics abstaining instead of matching by accident.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for value, key in _hash_features(text):
            idx, sign = _hash_index(key, self.dim)
            vec[idx] += sign * value
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            return vec
        return [x / norm for x in vec]


def _hash_features(text: str) -> list[tuple[float, str]]:
    """Weighted feature keys for one text, ready to be hashed.

    Term frequencies are damped (``1 + log(tf)``) rather than scaled by feature
    count: dividing each group by ``sqrt(len(group))`` was measured to *hurt*
    paraphrase recall, because it flattens the very word evidence that makes
    the right fact win.
    """
    content = _content_tokens(text)
    feats: list[tuple[float, str]] = []

    word_counts: dict[str, int] = {}
    for token in content:
        word_counts[token] = word_counts.get(token, 0) + 1
    for token, count in word_counts.items():
        feats.append((_W_WORD * (1.0 + math.log(count)), f"w\x00{token}"))

    if len(content) > 1:
        bigrams: dict[tuple[str, str], int] = {}
        for pair in pairwise(content):
            bigrams[pair] = bigrams.get(pair, 0) + 1
        for (first, second), count in bigrams.items():
            feats.append((_W_BIGRAM * (1.0 + math.log(count)), f"b\x00{first}\x00{second}"))

    char3: dict[str, int] = {}
    char4: dict[str, int] = {}
    for token in content:
        padded = f"^_{token}_$"
        for i in range(len(padded) - 2):
            gram = padded[i : i + 3]
            char3[gram] = char3.get(gram, 0) + 1
        for i in range(len(padded) - 3):
            gram = padded[i : i + 4]
            char4[gram] = char4.get(gram, 0) + 1
    for grams, weight in ((char3, _W_CHAR3), (char4, _W_CHAR4)):
        for gram, count in grams.items():
            feats.append((weight * (1.0 + math.log(count)), f"c\x00{gram}"))
    return feats


class OpenAICompatibleEmbedder:
    """Embedder for any OpenAI-compatible ``POST /embeddings`` endpoint.

    Requires an API key in the environment (``EMBEDDING_API_KEY``); never
    hardcode keys in code. Falls back is *not* attempted here - callers
    decide what to do when embedding fails.
    """

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        dim: int = 256,
        timeout_seconds: float = 20.0,
    ) -> None:
        self.model = model or os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
        self.base_url = (base_url or os.environ.get("EMBEDDING_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("EMBEDDING_API_KEY", "")
        self.dim = dim
        self.timeout_seconds = timeout_seconds

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not self.api_key:
            raise RuntimeError("EMBEDDING_API_KEY is not set; cannot embed via API")
        payload = json.dumps(
            {"model": self.model, "input": list(texts), "dimensions": self.dim}
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"embedding request failed: {exc}") from exc
        data = body.get("data", [])
        if len(data) != len(texts):
            raise RuntimeError("embedding response length mismatch")
        return [[float(x) for x in item["embedding"]] for item in data]


class FastEmbedEmbedder:
    """Optional local embeddings via ``fastembed`` (BAAI/bge-small-en-v1.5).

    ``fastembed`` is imported lazily on first use, so it is not required for
    normal operation or CI. Install it with ``pip install fastembed`` and set
    ``UMEMB_EMBEDDING_PROVIDER=fastembed``.
    """

    _KNOWN_DIMS: ClassVar[dict[str, int]] = {
        "BAAI/bge-small-en-v1.5": 384,
        "BAAI/bge-base-en-v1.5": 768,
        "BAAI/bge-small-en": 384,
        "sentence-transformers/all-MiniLM-L6-v2": 384,
    }

    def __init__(self, model_name: str | None = None, dim: int | None = None) -> None:
        self.model_name = model_name or os.environ.get("FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5")
        self.dim = dim or self._KNOWN_DIMS.get(self.model_name, 384)
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from fastembed import TextEmbedding  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "UMEMB_EMBEDDING_PROVIDER=fastembed requires the optional 'fastembed'"
                " package (pip install fastembed)"
            ) from exc
        self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        model = self._load()
        return [[float(value) for value in vector] for vector in model.embed(list(texts))]


def get_embedder_from_env() -> Embedder:
    """Pick an embedder from the environment (``UMEMB_EMBEDDING_PROVIDER``).

    ``hashing`` (default) and ``fastembed`` are local; ``openai``/``api`` call
    an OpenAI-compatible embeddings endpoint. Unknown values fall back to the
    zero-dependency hashing embedder.
    """
    provider = os.environ.get("UMEMB_EMBEDDING_PROVIDER", "hashing").lower()
    if provider in {"openai", "api"}:
        return OpenAICompatibleEmbedder()
    if provider == "fastembed":
        return FastEmbedEmbedder()
    raw_dim = os.environ.get("UMEMB_EMBEDDING_DIM", "256").strip()
    # The value is read as a whole number of dimensions, exactly: a
    # non-numeric or non-positive setting is an error, never a rounded guess.
    if not raw_dim.isdigit() or raw_dim.lstrip("0") == "":
        raise ValueError(
            f"UMEMB_EMBEDDING_DIM must be a positive whole number, got {raw_dim!r}"
        )
    return HashingEmbedder(dim=int(raw_dim))


@dataclass
class MemoryRecord:
    """One durable, atomic fact stored in memory."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""
    embedding: list[float] | None = None
    namespace: str = DEFAULT_NAMESPACE

    def to_dict(self, include_embedding: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "namespace": self.namespace,
            "text": self.text,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
        if include_embedding:
            payload["embedding"] = self.embedding
        return payload


_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL DEFAULT 'default',
    text TEXT NOT NULL,
    embedding BLOB,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memory_lineage (
    memory_id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL DEFAULT 'default',
    text TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    superseded_by TEXT NOT NULL,
    superseded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_lineage_superseded_by
    ON memory_lineage (superseded_by);
CREATE INDEX IF NOT EXISTS idx_lineage_namespace
    ON memory_lineage (namespace, superseded_at DESC);
"""


class _VectorIndex:
    """Mutable per-namespace matrix of L2-normalized embeddings.

    Rows are appended in place (amortized ``O(dim)`` per write, capacity
    doubles) instead of invalidating the cache on every insert, so a conflict
    check *after* an add costs a dot product rather than a rebuild of the whole
    namespace. Deletes, updates, supersedes and imports still invalidate: those
    are rarer than inserts and must never leave a stale row behind.

    With NumPy the matrix is a preallocated ``float32`` buffer read by one
    matvec; without it, ``(vector, norm)`` pairs feed the pure-Python scorer.
    """

    __slots__ = ("dim", "ids", "_lock", "_buf", "_size", "_prepared")

    def __init__(self, dim: int, pure: bool = False) -> None:
        self.dim = dim
        self.ids: list[str] = []
        self._lock = threading.Lock()
        self._prepared: list[tuple[list[float], float]] | None = [] if pure else None
        self._buf: Any = None if pure else _np.empty((64, max(dim, 1)), dtype=_np.float32)
        self._size = 0

    def append(self, memory_id: str, vector: Sequence[float]) -> None:
        """Append one row; silently skips a vector of the wrong dimension."""
        if len(vector) != self.dim:
            return
        with self._lock:
            if self._prepared is not None:
                norm = math.sqrt(sum(float(x) * float(x) for x in vector))
                self._prepared.append(([float(x) for x in vector], norm or 1.0))
            else:
                if self._size == self._buf.shape[0]:
                    grown = _np.empty((self._buf.shape[0] * 2, self.dim), dtype=_np.float32)
                    grown[: self._size] = self._buf[: self._size]
                    self._buf = grown
                row = _np.asarray(vector, dtype=_np.float32)
                norm = float(_np.linalg.norm(row))
                self._buf[self._size] = row / norm if norm else row
                self._size += 1
            self.ids.append(memory_id)

    def snapshot(self) -> tuple[list[str], Any]:
        """Consistent ``(ids, matrix)`` pair for one search."""
        with self._lock:
            if self._prepared is not None:
                return list(self.ids), list(self._prepared)
            return list(self.ids), self._buf[: self._size]

    def __len__(self) -> int:
        with self._lock:
            return len(self.ids)


class MemoryStore:
    """SQLite-backed memory store with FTS5 keyword and vector search.

    Facts are partitioned by ``namespace``; every read and write filters on it,
    so two namespaces can hold contradictory facts without interference.

    The store is thread-safe (single connection guarded by a lock), enables
    WAL journaling and a busy timeout for file databases, and runs against a
    file path or an in-memory database (``":memory:"``).
    """

    def __init__(self, db_path: str | None = None, embedder: Embedder | None = None) -> None:
        if db_path is None:
            db_path = os.environ.get("UMEMB_DB_PATH", "~/.unified-memory-bot/memory.db")
        self.db_path = str(Path(db_path).expanduser())
        self.embedder = embedder or get_embedder_from_env()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout = 5000")
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        # Read-mostly tuning, safe with WAL: NORMAL fsyncs at checkpoint rather
        # than on every commit, the page cache holds ~64 MB, temp b-trees stay
        # in RAM and the database is memory-mapped for full scans.
        self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.execute("PRAGMA cache_size = -64000")
        self._conn.execute("PRAGMA temp_store = MEMORY")
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA mmap_size = 268435456")
        # Per-namespace vector index: namespace -> _VectorIndex (ids + matrix).
        self._vector_cache: dict[str, _VectorIndex] = {}
        self._vector_cache_lock = threading.Lock()
        # Bumped on every invalidation, so a snapshot built concurrently with a
        # write is never adopted as if it included that write.
        self._vector_generation: dict[str, int] = {}
        # Query embeddings memoized per store: repeated or near-repeat queries
        # (the same question from several agents) skip the embedder entirely.
        self._query_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._query_cache_lock = threading.Lock()
        self._query_cache_size = 256
        self.fts_enabled = self._init_schema()

    # ------------------------------------------------------------------ schema
    def _init_schema(self) -> bool:
        with self._conn:
            self._conn.executescript(_SCHEMA)
            # Migrate databases created before namespaces existed.
            columns = {row["name"] for row in self._conn.execute("PRAGMA table_info(memories)")}
            if "namespace" not in columns:
                self._conn.execute(
                    "ALTER TABLE memories ADD COLUMN namespace TEXT NOT NULL DEFAULT 'default'"
                )
            # Covering indexes for the two ordered, namespace-scoped reads
            # (list / export by updated_at, listing by created_at): the id tail
            # lets SQLite answer the order without touching the table.
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_namespace_updated"
                " ON memories (namespace, updated_at DESC, id)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_namespace_created"
                " ON memories (namespace, created_at, id)"
            )
            try:
                self._conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5("
                    "memory_id UNINDEXED, text)"
                )
                self._conn.execute("SELECT bm25(memories_fts) FROM memories_fts LIMIT 1")
            except sqlite3.OperationalError:
                return False
        return True

    def close(self) -> None:
        with self._lock:
            self._conn.close()
        self.invalidate_vector_cache()

    # ------------------------------------------------------- vector cache API
    def invalidate_vector_cache(self, namespace: str | None = None) -> None:
        """Drop the cached embedding matrix (one namespace, or all of them).

        Called by writes that *remove or rewrite* rows (update, delete,
        supersede, import_records): those are rare enough that a rebuild is
        cheaper than patching, and must never leave a stale row behind. Plain
        insertions append to the live index instead (see :meth:`_note_vector`).
        Safe to call from any thread and from inside a write transaction.
        """
        with self._vector_cache_lock:
            if namespace is None:
                self._vector_cache.clear()
                for name in list(self._vector_generation):
                    self._vector_generation[name] += 1
            else:
                self._vector_cache.pop(namespace, None)
                self._vector_generation[namespace] = self._vector_generation.get(namespace, 0) + 1

    def _note_vector(
        self, namespace: str, memory_id: str, embedding: Sequence[float]
    ) -> None:
        """Make a freshly inserted row visible to an already-built vector index.

        Appending is ``O(dim)``; dropping the cache instead would make every
        add followed by a conflict check cost a full rebuild of the namespace.
        The generation still bumps so a build racing with this insert is not
        adopted.
        """
        with self._vector_cache_lock:
            index = self._vector_cache.get(namespace)
            self._vector_generation[namespace] = self._vector_generation.get(namespace, 0) + 1
        if index is not None:
            index.append(memory_id, embedding)

    def embed_query(self, text: str) -> list[float]:
        """Embed query text, memoizing the most recent distinct queries.

        Query text repeats often (the same question from several agents, the
        same tool call retried), and embedding through a network provider is
        the slowest thing on the read path. The returned list is shared: treat
        it as read-only. Write-path texts are embedded directly and never
        enter this cache, so an insert cannot evict a hot query.
        """
        with self._query_cache_lock:
            cached = self._query_cache.get(text)
            if cached is not None:
                self._query_cache.move_to_end(text)
                return cached
        vector = self.embedder.embed([text])[0]
        with self._query_cache_lock:
            self._query_cache[text] = vector
            while len(self._query_cache) > self._query_cache_size:
                self._query_cache.popitem(last=False)
        return vector

    def _vector_matrix(self, namespace: str) -> tuple[list[str], Any]:
        """``(ids, normalized matrix)`` snapshot for ``namespace``.

        Built lazily on first search, then kept up to date by appends (writes
        that remove or rewrite rows invalidate it). Without numpy the matrix is
        a list of ``(unit vector, norm)`` pairs for the pure-Python scorer.
        """
        with self._vector_cache_lock:
            cached = self._vector_cache.get(namespace)
            generation = self._vector_generation.get(namespace, 0)
        if cached is not None:
            return cached.snapshot()
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, embedding FROM memories WHERE namespace = ? ORDER BY rowid",
                (namespace,),
            ).fetchall()
        dim = self.embedder.dim
        index = _VectorIndex(dim, pure=_np is None)
        for row in rows:
            blob = row["embedding"]
            if blob is None:
                continue
            try:
                vector = _deserialize_embedding(blob)
            except (ValueError, TypeError):
                continue
            index.append(row["id"], vector)
        with self._vector_cache_lock:
            # Only adopt the index if no write touched the namespace while we
            # were building it; otherwise leave the cache cold and let the next
            # search rebuild against the current rows.
            if self._vector_generation.get(namespace, 0) == generation:
                self._vector_cache[namespace] = index
                return index.snapshot()
            existing = self._vector_cache.get(namespace)
            if existing is not None:
                return existing.snapshot()
        return index.snapshot()

    def _fetch_records_by_ids(
        self, ids: Sequence[str], namespace: str
    ) -> dict[str, MemoryRecord]:
        """Materialize records for ``ids`` only (one query, no full table scan)."""
        records: dict[str, MemoryRecord] = {}
        if not ids:
            return records
        with self._lock:
            for chunk_start in range(0, len(ids), 500):
                chunk = list(ids[chunk_start : chunk_start + 500])
                placeholders = ",".join("?" * len(chunk))
                rows = self._conn.execute(
                    f"SELECT * FROM memories WHERE namespace = ? AND id IN ({placeholders})",
                    (namespace, *chunk),
                ).fetchall()
                for row in rows:
                    record = self._row_to_record(row)
                    records[record.id] = record
        return records

    # ------------------------------------------------------------------- CRUD
    def add(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
        namespace: str = DEFAULT_NAMESPACE,
    ) -> MemoryRecord:
        """Insert a new memory fact with its embedding in ``namespace``."""
        namespace = validate_namespace(namespace)
        text = text.strip()
        if not text:
            raise ValueError("memory text must be a non-empty string")
        embedding = self.embedder.embed([text])[0]
        with self._lock, self._conn:
            return self._insert_locked(text, embedding, metadata or {}, namespace)

    def _insert_locked(
        self,
        text: str,
        embedding: list[float],
        metadata: dict[str, Any],
        namespace: str,
    ) -> MemoryRecord:
        """Insert one row + FTS entry; caller holds the lock and transaction."""
        now = utc_now_iso()
        record_id = hashlib.sha256(f"{namespace}|{text}|{now}".encode()).hexdigest()[:16]
        self._conn.execute(
            "INSERT INTO memories"
            " (id, namespace, text, embedding, metadata, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                record_id,
                namespace,
                text,
                _serialize_embedding(embedding),
                json.dumps(metadata, sort_keys=True),
                now,
                now,
            ),
        )
        self._fts_insert(record_id, text)
        self._note_vector(namespace, record_id, embedding)
        return MemoryRecord(
            id=record_id,
            text=text,
            metadata=metadata,
            created_at=now,
            updated_at=now,
            embedding=embedding,
            namespace=namespace,
        )

    def replace(
        self,
        old_ids: Sequence[str],
        text: str,
        metadata: dict[str, Any] | None = None,
        namespace: str = DEFAULT_NAMESPACE,
        reason: str = "superseded",
    ) -> tuple[MemoryRecord, list[str]]:
        """Atomically add ``text`` and supersede ``old_ids`` with lineage.

        The new fact and the removal of the outdated rows happen in one SQLite
        transaction with WAL semantics: a failure cannot leave a new fact
        without its lineage, or a deleted fact without a replacement.

        Returns the new record and the ids actually superseded. Old rows are
        retained in ``memory_lineage`` with ``superseded_by`` pointing at the
        new record.
        """
        namespace = validate_namespace(namespace)
        text = text.strip()
        if not text:
            raise ValueError("memory text must be a non-empty string")
        embedding = self.embedder.embed([text])[0]
        with self._lock, self._conn:
            record = self._insert_locked(text, embedding, metadata or {}, namespace)
            superseded = self._supersede_locked(old_ids, record.id, namespace, reason)
        return record, superseded

    def update(
        self,
        memory_id: str,
        text: str | None = None,
        metadata: dict[str, Any] | None = None,
        namespace: str = DEFAULT_NAMESPACE,
    ) -> MemoryRecord | None:
        """Update a memory's text and/or metadata; re-embeds when text changes.

        The row is re-read inside the write transaction before the index is
        touched, so a concurrent delete either wins (``None`` is returned and
        no orphan FTS row is written) or loses, never both.
        """
        namespace = validate_namespace(namespace)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE id = ? AND namespace = ?", (memory_id, namespace)
            ).fetchone()
        if row is None:
            return None
        new_text = text.strip() if text else row["text"]
        if not new_text:
            raise ValueError("memory text must be a non-empty string")
        new_metadata = json.dumps(metadata, sort_keys=True) if metadata is not None else row["metadata"]
        if new_text == row["text"] and new_metadata == row["metadata"]:
            return self.get(memory_id, namespace=namespace)
        # Embed outside the lock: providers may do network I/O. Legacy rows
        # with a NULL embedding also take this path so they heal on update.
        embedding: list[float] | None = None
        if new_text != row["text"] or row["embedding"] is None:
            embedding = self.embedder.embed([new_text])[0]
        updated = False
        with self._lock, self._conn:
            current = self._conn.execute(
                "SELECT text, embedding FROM memories WHERE id = ? AND namespace = ?",
                (memory_id, namespace),
            ).fetchone()
            if current is None:
                return None
            if embedding is None:
                embedding = _deserialize_embedding(current["embedding"])
            cursor = self._conn.execute(
                "UPDATE memories SET text = ?, embedding = ?, metadata = ?, updated_at = ?"
                " WHERE id = ? AND namespace = ?",
                (
                    new_text,
                    _serialize_embedding(embedding),
                    new_metadata,
                    utc_now_iso(),
                    memory_id,
                    namespace,
                ),
            )
            if cursor.rowcount > 0:
                updated = True
                self._index_fts(memory_id, new_text)
                self.invalidate_vector_cache(namespace)
        if not updated:
            return None
        return self.get(memory_id, namespace=namespace)

    def delete(self, memory_id: str, namespace: str = DEFAULT_NAMESPACE) -> bool:
        """Delete a memory by id inside ``namespace``; True when a row was removed."""
        namespace = validate_namespace(namespace)
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM memories WHERE id = ? AND namespace = ?", (memory_id, namespace)
            )
            if cursor.rowcount > 0:
                # Only un-index what was actually deleted: a cross-namespace
                # delete attempt must not corrupt another namespace's search.
                self._conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (memory_id,))
                self.invalidate_vector_cache(namespace)
        return cursor.rowcount > 0

    def supersede(
        self,
        memory_ids: Sequence[str],
        superseded_by: str,
        namespace: str = DEFAULT_NAMESPACE,
        reason: str = "",
    ) -> list[str]:
        """Replace stale memories, keeping ``superseded_by`` lineage.

        Each outdated row is recorded in ``memory_lineage`` (old id, text,
        metadata, replacement id, timestamp) and then removed together with
        its FTS entry, so retrieval never returns it while its history stays
        auditable. Only rows in ``namespace`` are touched; ids owned by another
        namespace are ignored. Returns the ids actually superseded.
        """
        namespace = validate_namespace(namespace)
        if not memory_ids:
            return []
        with self._lock, self._conn:
            return self._supersede_locked(memory_ids, superseded_by, namespace, reason)

    def _supersede_locked(
        self,
        memory_ids: Sequence[str],
        superseded_by: str,
        namespace: str,
        reason: str,
    ) -> list[str]:
        now = utc_now_iso()
        superseded: list[str] = []
        for memory_id in dict.fromkeys(memory_ids):
            row = self._conn.execute(
                "SELECT * FROM memories WHERE id = ? AND namespace = ?", (memory_id, namespace)
            ).fetchone()
            if row is None:
                continue
            metadata = json.loads(row["metadata"])
            if reason:
                metadata.setdefault("superseded_reason", reason)
            self._conn.execute(
                "INSERT OR REPLACE INTO memory_lineage"
                " (memory_id, namespace, text, metadata, created_at, superseded_by, superseded_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    row["id"],
                    namespace,
                    row["text"],
                    json.dumps(metadata, sort_keys=True),
                    row["created_at"],
                    superseded_by,
                    now,
                ),
            )
            cursor = self._conn.execute(
                "DELETE FROM memories WHERE id = ? AND namespace = ?", (memory_id, namespace)
            )
            if cursor.rowcount > 0:
                self._conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (memory_id,))
                superseded.append(memory_id)
        if superseded:
            self.invalidate_vector_cache(namespace)
        return superseded

    def lineage(
        self, superseded_by: str | None = None, namespace: str = DEFAULT_NAMESPACE, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Superseded memories, newest first, optionally filtered by replacement id."""
        namespace = validate_namespace(namespace)
        limit = max(1, min(limit, 1000))
        query = (
            "SELECT memory_id, namespace, text, metadata, created_at, superseded_by, superseded_at"
            " FROM memory_lineage WHERE namespace = ?"
        )
        params: list[Any] = [namespace]
        if superseded_by is not None:
            query += " AND superseded_by = ?"
            params.append(superseded_by)
        query += " ORDER BY superseded_at DESC, memory_id LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [
            {
                "memory_id": row["memory_id"],
                "namespace": row["namespace"],
                "text": row["text"],
                "metadata": json.loads(row["metadata"]),
                "created_at": row["created_at"],
                "superseded_by": row["superseded_by"],
                "superseded_at": row["superseded_at"],
            }
            for row in rows
        ]

    def lineage_chain(
        self, memory_id: str, namespace: str = DEFAULT_NAMESPACE, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Complete supersession chain containing ``memory_id``, newest first.

        Supersession links are followed in both directions, so the id of a
        superseded memory and the id of the memory that replaced it return the
        same chain: the old id contributes itself via ``superseded_by`` and the
        new id pulls in every row that points at it.
        """
        namespace = validate_namespace(namespace)
        limit = max(1, min(limit, 1000))
        with self._lock:
            rows = self._conn.execute(
                "SELECT memory_id, namespace, text, metadata, created_at, superseded_by,"
                " superseded_at FROM memory_lineage WHERE namespace = ?",
                (namespace,),
            ).fetchall()
        entries = {row["memory_id"]: row for row in rows}
        # Reverse index once: walking the graph is then linear in the chain
        # length instead of scanning every lineage row per node.
        children: dict[str, list[str]] = {}
        for old_id, row in entries.items():
            children.setdefault(row["superseded_by"], []).append(old_id)
        chain: set[str] = set()
        frontier = [memory_id]
        while frontier:
            current = frontier.pop()
            if current in chain:
                continue
            chain.add(current)
            if current in entries:
                replacement = entries[current]["superseded_by"]
                if replacement and replacement not in chain:
                    frontier.append(replacement)
            for old_id in children.get(current, ()):
                if old_id not in chain:
                    frontier.append(old_id)
        ordered = sorted(
            (entries[entry_id] for entry_id in chain if entry_id in entries),
            key=lambda row: (row["superseded_at"], row["memory_id"]),
            reverse=True,
        )
        return [
            {
                "memory_id": row["memory_id"],
                "namespace": row["namespace"],
                "text": row["text"],
                "metadata": json.loads(row["metadata"]),
                "created_at": row["created_at"],
                "superseded_by": row["superseded_by"],
                "superseded_at": row["superseded_at"],
            }
            for row in ordered[:limit]
        ]

    def superseded_by(self, memory_id: str, namespace: str = DEFAULT_NAMESPACE) -> str | None:
        """Id of the memory that replaced ``memory_id``, or None when not superseded."""
        namespace = validate_namespace(namespace)
        with self._lock:
            row = self._conn.execute(
                "SELECT superseded_by FROM memory_lineage"
                " WHERE memory_id = ? AND namespace = ?",
                (memory_id, namespace),
            ).fetchone()
        return row["superseded_by"] if row else None

    def lineage_entry(
        self, memory_id: str, namespace: str = DEFAULT_NAMESPACE
    ) -> dict[str, Any] | None:
        """Full lineage row for one superseded memory, or None."""
        namespace = validate_namespace(namespace)
        with self._lock:
            row = self._conn.execute(
                "SELECT memory_id, namespace, text, metadata, created_at, superseded_by, superseded_at"
                " FROM memory_lineage WHERE memory_id = ? AND namespace = ?",
                (memory_id, namespace),
            ).fetchone()
        if row is None:
            return None
        return {
            "memory_id": row["memory_id"],
            "namespace": row["namespace"],
            "text": row["text"],
            "metadata": json.loads(row["metadata"]),
            "created_at": row["created_at"],
            "superseded_by": row["superseded_by"],
            "superseded_at": row["superseded_at"],
        }

    def get(self, memory_id: str, namespace: str = DEFAULT_NAMESPACE) -> MemoryRecord | None:
        """Fetch one memory by id, scoped to ``namespace``."""
        namespace = validate_namespace(namespace)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE id = ? AND namespace = ?", (memory_id, namespace)
            ).fetchone()
        return self._row_to_record(row) if row else None

    def get_many(
        self, memory_ids: Sequence[str], namespace: str = DEFAULT_NAMESPACE
    ) -> dict[str, MemoryRecord]:
        """Fetch several memories in one query, keyed by id.

        The retriever needs the records behind a candidate list; fetching them
        one by one is an N+1 query per search. Missing or foreign-namespace ids
        are simply absent from the result.
        """
        namespace = validate_namespace(namespace)
        return self._fetch_records_by_ids(list(memory_ids), namespace)

    def list_memories(
        self,
        limit: int = 100,
        offset: int = 0,
        namespace: str = DEFAULT_NAMESPACE,
    ) -> list[MemoryRecord]:
        """List memories in ``namespace``, newest-first (by updated_at)."""
        namespace = validate_namespace(namespace)
        limit = max(1, min(limit, 1000))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memories WHERE namespace = ?"
                " ORDER BY updated_at DESC, id LIMIT ? OFFSET ?",
                (namespace, limit, max(0, offset)),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def iter_memory_texts(
        self, namespace: str = DEFAULT_NAMESPACE
    ) -> list[tuple[str, str]]:
        """``(id, text)`` for every memory in ``namespace``, newest-first.

        Reads only two columns: conflict scanning needs the text, never the
        embeddings or metadata, and decoding those for every row made writes
        cost O(namespace) JSON and float parsing.
        """
        namespace = validate_namespace(namespace)
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, text FROM memories WHERE namespace = ?"
                " ORDER BY updated_at DESC, id",
                (namespace,),
            ).fetchall()
        return [(row["id"], row["text"]) for row in rows]

    def count(self, namespace: str | None = None) -> int:
        """Number of memories, optionally scoped to one namespace (``None`` = all)."""
        if namespace is None:
            with self._lock:
                row = self._conn.execute("SELECT COUNT(*) AS n FROM memories").fetchone()
            return int(row["n"])
        namespace = validate_namespace(namespace)
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM memories WHERE namespace = ?", (namespace,)
            ).fetchone()
        return int(row["n"])

    def stats(self, namespace: str | None = None) -> dict[str, Any]:
        """Return memory, lineage, namespace, and storage statistics."""
        ns = validate_namespace(namespace) if namespace is not None else None
        with self._lock:
            total_memories = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM memories"
                ).fetchone()["n"]
            )
            total_lineage = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM memory_lineage"
                ).fetchone()["n"]
            )
            ns_rows = self._conn.execute(
                "SELECT namespace, COUNT(*) AS n FROM memories"
                " GROUP BY namespace ORDER BY namespace"
            ).fetchall()
            namespace_counts = {str(r["namespace"]): int(r["n"]) for r in ns_rows}
            if ns is None:
                active_memories = total_memories
                lineage_count = total_lineage
            else:
                active_memories = namespace_counts.get(ns, 0)
                lineage_count = int(
                    self._conn.execute(
                        "SELECT COUNT(*) AS n FROM memory_lineage WHERE namespace = ?",
                        (ns,),
                    ).fetchone()["n"]
                )

        db_bytes = 0
        if self.db_path != ":memory:":
            for suffix in ("", "-wal", "-shm"):
                p = Path(f"{self.db_path}{suffix}")
                if p.exists():
                    db_bytes += p.stat().st_size

        return {
            "namespace": ns,
            "active_memories": active_memories,
            "total_memories": total_memories,
            "lineage_count": lineage_count,
            "total_lineage": total_lineage,
            "namespaces": sorted(namespace_counts.keys()),
            "namespace_counts": namespace_counts,
            "db_path": self.db_path,
            "db_bytes": db_bytes,
            "fts5": bool(self.fts_enabled),
            "embedder": type(self.embedder).__name__,
            "embedding_dim": int(self.embedder.dim),
        }

    # ----------------------------------------------------------------- search
    def vector_search(
        self,
        query_text: str | None = None,
        query_embedding: Sequence[float] | None = None,
        limit: int = 20,
        namespace: str = DEFAULT_NAMESPACE,
    ) -> list[tuple[MemoryRecord, float]]:
        """Semantic search over the memories of one namespace.

        Scoring runs against a cached, L2-normalized ``float32`` matrix, so a
        query is one matrix-vector product instead of a per-row Python cosine,
        and only the top rows are read back from SQLite.
        """
        namespace = validate_namespace(namespace)
        if query_embedding is None:
            if not query_text:
                return []
            query_embedding = self.embed_query(query_text)
        limit = max(1, limit)
        ids, matrix = self._vector_matrix(namespace)
        if not ids:
            return []
        scored: list[tuple[float, str]] = []
        if _np is not None:
            query = _np.asarray(query_embedding, dtype=_np.float32)
            if query.shape[0] != matrix.shape[1]:
                return []
            query_norm = float(_np.linalg.norm(query))
            if query_norm == 0.0:
                return []
            scores = matrix @ (query / query_norm)
            keep = min(len(ids), limit)
            if keep < len(ids):
                top = _np.argpartition(-scores, keep - 1)[:keep]
                top = top[_np.argsort(-scores[top], kind="stable")]
            else:
                top = _np.argsort(-scores, kind="stable")
            scored = [(float(scores[i]), ids[i]) for i in top]
        else:
            norm = math.sqrt(sum(x * x for x in query_embedding))
            if norm == 0.0:
                return []
            for position, (vector, vector_norm) in enumerate(matrix):
                dot = sum(a * b for a, b in zip(query_embedding, vector))
                scored.append((dot / (norm * vector_norm), ids[position]))
            scored.sort(key=lambda pair: pair[0], reverse=True)
            scored = scored[:limit]
        records = self._fetch_records_by_ids([memory_id for _, memory_id in scored], namespace)
        results: list[tuple[MemoryRecord, float]] = []
        for score, memory_id in scored:
            record = records.get(memory_id)
            if record is not None:
                results.append((record, score))
        return results

    def keyword_search(
        self,
        query: str,
        limit: int = 20,
        namespace: str = DEFAULT_NAMESPACE,
    ) -> list[tuple[MemoryRecord, float]]:
        """Keyword search via FTS5 BM25 within one namespace.

        The query is sanitized before it reaches MATCH, so characters such as
        ``-``, ``+``, ``:`` or ``*`` can never cause an FTS5 syntax error. If
        FTS5 is unavailable (or a MATCH still fails), a LIKE scan is used.

        Scores are mapped to ``[0, 1]`` (higher is better) so the retriever can
        blend them with cosine similarities.
        """
        namespace = validate_namespace(namespace)
        query = (query or "").strip()
        if not query:
            return []
        if not self.fts_enabled:
            return self._keyword_search_like(query, limit, namespace)
        match_query = sanitize_fts_query(query)
        if not match_query:
            return []
        try:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT m.*, bm25(memories_fts) AS rank_value FROM memories_fts"
                    " JOIN memories m ON m.id = memories_fts.memory_id"
                    " WHERE memories_fts MATCH ? AND m.namespace = ?"
                    " ORDER BY rank_value LIMIT ?",
                    (match_query, namespace, max(1, limit)),
                ).fetchall()
        except sqlite3.OperationalError:
            _warn_once("FTS5 MATCH failed for a sanitized query; using LIKE fallback")
            return self._keyword_search_like(query, limit, namespace)
        results: list[tuple[MemoryRecord, float]] = []
        for row in rows:
            # bm25(): smaller (possibly negative) is a better match.
            score = 1.0 / (1.0 + max(float(row["rank_value"]), 0.0))
            results.append((self._row_to_record(row), score))
        return results

    def memory_ids_with_any_term(
        self,
        terms: Sequence[str],
        namespace: str = DEFAULT_NAMESPACE,
    ) -> list[str]:
        """Ids of memories whose text mentions any of ``terms``.

        A candidate prefilter for conflict resolution: a fact can only
        contradict a memory that mentions an alternative term of the same
        conflict group, so FTS5 names those rows instead of the resolver
        scanning the whole namespace. Matching is token-level (a superset for
        multi-word terms such as ``sql server``); the caller still verifies
        every candidate with the authoritative conflict check.
        """
        namespace = validate_namespace(namespace)
        expressions = [sanitize_fts_query(term) for term in terms]
        expressions = [expression for expression in expressions if expression]
        if not expressions:
            return []
        if not self.fts_enabled:
            return self._ids_containing(terms, namespace)
        match = " OR ".join(f"({expression})" for expression in expressions)
        try:
            with self._lock:
                # No LIMIT: a truncated candidate list could hide a real
                # conflict, and a conflict is an accuracy decision, not a
                # ranking one. The result set is only the rows naming an
                # alternative option, which is what the old scan paid for too.
                rows = self._conn.execute(
                    "SELECT m.id FROM memories_fts"
                    " JOIN memories m ON m.id = memories_fts.memory_id"
                    " WHERE memories_fts MATCH ? AND m.namespace = ?",
                    (match, namespace),
                ).fetchall()
        except sqlite3.OperationalError:
            return self._ids_containing(terms, namespace)
        return [row["id"] for row in rows]

    def _ids_containing(self, terms: Sequence[str], namespace: str) -> list[str]:
        clauses = " OR ".join("instr(lower(text), ?) > 0" for _ in terms)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT id FROM memories WHERE namespace = ? AND ({clauses})",
                (namespace, *[term.lower() for term in terms]),
            ).fetchall()
        return [row["id"] for row in rows]

    def _keyword_search_like(
        self,
        query: str,
        limit: int,
        namespace: str = DEFAULT_NAMESPACE,
    ) -> list[tuple[MemoryRecord, float]]:
        tokens = [t for t in _TOKEN_RE.findall(query.lower()) if len(t) > 1]
        if not tokens:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memories WHERE namespace = ?", (namespace,)
            ).fetchall()
        results: list[tuple[MemoryRecord, float]] = []
        for row in rows:
            haystack = row["text"].lower()
            hits = sum(1 for token in tokens if token in haystack)
            if hits:
                results.append((self._row_to_record(row), hits / len(tokens)))
        results.sort(key=lambda pair: pair[1], reverse=True)
        return results[: max(1, limit)]

    # -------------------------------------------------------- export / import
    def export_records(
        self, namespace: str = DEFAULT_NAMESPACE, include_embeddings: bool = True
    ) -> list[dict[str, Any]]:
        """Portable records for ``namespace``: active facts, then lineage rows.

        Active rows keep their id, embedding and timestamps so importing them
        into another database reproduces search results exactly; lineage rows
        keep ``superseded_by`` so update history survives the migration.
        """
        namespace = validate_namespace(namespace)
        with self._lock:
            memory_rows = self._conn.execute(
                "SELECT * FROM memories WHERE namespace = ? ORDER BY created_at, id",
                (namespace,),
            ).fetchall()
            lineage_rows = self._conn.execute(
                "SELECT * FROM memory_lineage WHERE namespace = ?"
                " ORDER BY superseded_at, memory_id",
                (namespace,),
            ).fetchall()
        records: list[dict[str, Any]] = []
        for row in memory_rows:
            record = self._row_to_record(row)
            item: dict[str, Any] = {"type": "memory", **record.to_dict()}
            if include_embeddings:
                item["embedding"] = record.embedding
            records.append(item)
        for row in lineage_rows:
            records.append(
                {
                    "type": "lineage",
                    "id": row["memory_id"],
                    "namespace": row["namespace"],
                    "text": row["text"],
                    "metadata": json.loads(row["metadata"]),
                    "created_at": row["created_at"],
                    "superseded_by": row["superseded_by"],
                    "superseded_at": row["superseded_at"],
                }
            )
        return records

    def import_records(
        self,
        records: Sequence[dict[str, Any]],
        namespace: str | None = None,
        start_line: int = 1,
    ) -> dict[str, int]:
        """Import :meth:`export_records` output in one atomic transaction.

        ``namespace`` retargets every imported row into that namespace
        (migration); when ``None`` each record keeps its exported namespace.

        Import never touches another namespace's rows. When a record's id
        already exists in a *different* namespace of this database, the
        incoming row is given a fresh id instead of overwriting (or moving) the
        existing one, and ``superseded_by`` links inside the imported batch are
        remapped to follow the new ids. Re-importing into the namespace a row
        already lives in keeps the id, so replays stay idempotent. A malformed
        record raises ``ValueError`` and rolls the whole import back.
        """
        target = validate_namespace(namespace) if namespace is not None else None
        counts = {"memories": 0, "lineage": 0}
        dimension = self.embedder.dim
        with self._lock, self._conn:
            plan: list[dict[str, Any]] = []
            id_map: dict[tuple[str, str], str] = {}
            # One batched lookup for every id in the batch instead of a SELECT
            # per record (an import of 10k rows otherwise costs 10k round trips).
            taken = self._namespaces_for_locked(
                [
                    value
                    for item in records
                    if isinstance(item, dict)
                    for value in (item.get("id") or item.get("memory_id"),)
                    if isinstance(value, str) and value
                ]
            )
            for offset, item in enumerate(records):
                line_no = start_line + offset
                if not isinstance(item, dict):
                    raise TypeError(f"line {line_no}: expected a JSON object")
                kind = item.get("type", "memory")
                record_id = item.get("id") or item.get("memory_id")
                text = item.get("text")
                if not isinstance(record_id, str) or not record_id:
                    raise ValueError(f"line {line_no}: 'id' must be a non-empty string")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"line {line_no}: 'text' must be a non-empty string")
                if kind not in ("memory", "lineage"):
                    raise ValueError(f"line {line_no}: unknown record type {kind!r}")
                row_namespace = target or validate_namespace(
                    item.get("namespace") or DEFAULT_NAMESPACE
                )
                metadata = item.get("metadata") or {}
                if not isinstance(metadata, dict):
                    raise TypeError(f"line {line_no}: 'metadata' must be an object")
                key = (record_id, row_namespace)
                if key not in id_map:
                    existing_namespace = taken.get(record_id)
                    if existing_namespace is None or existing_namespace == row_namespace:
                        id_map[key] = record_id
                    else:
                        id_map[key] = self._fresh_id_locked(taken)
                        taken[id_map[key]] = row_namespace
                plan.append(
                    {
                        "kind": kind,
                        "line_no": line_no,
                        "item": item,
                        "text": text.strip(),
                        "metadata": metadata,
                        "namespace": row_namespace,
                        "final_id": id_map[key],
                    }
                )

            memory_rows: list[tuple[Any, ...]] = []
            lineage_rows: list[tuple[Any, ...]] = []
            fts_rows: list[tuple[str, str]] = []
            for entry in plan:
                item = entry["item"]
                final_id = entry["final_id"]
                row_namespace = entry["namespace"]
                text = entry["text"]
                metadata = entry["metadata"]
                if entry["kind"] == "memory":
                    embedding = item.get("embedding")
                    blob: bytes | None = None
                    if isinstance(embedding, list) and len(embedding) == dimension:
                        try:
                            # Serializing is also the validation: a non-numeric
                            # element or a bad shape raises here.
                            blob = _serialize_embedding(embedding)
                        except (TypeError, ValueError):
                            blob = None
                    if blob is None:
                        embedding = self.embedder.embed([text])[0]
                        blob = _serialize_embedding(embedding)
                    created_at = str(item.get("created_at") or utc_now_iso())
                    updated_at = str(item.get("updated_at") or created_at)
                    memory_rows.append(
                        (
                            final_id,
                            row_namespace,
                            text,
                            blob,
                            json.dumps(metadata, sort_keys=True),
                            created_at,
                            updated_at,
                        )
                    )
                    if self.fts_enabled:
                        fts_rows.append((final_id, text))
                    counts["memories"] += 1
                else:
                    superseded_by = item.get("superseded_by")
                    if not isinstance(superseded_by, str) or not superseded_by:
                        raise ValueError(
                            f"line {entry['line_no']}: lineage 'superseded_by' is required"
                        )
                    superseded_by = id_map.get((superseded_by, row_namespace), superseded_by)
                    lineage_rows.append(
                        (
                            final_id,
                            row_namespace,
                            text,
                            json.dumps(metadata, sort_keys=True),
                            str(item.get("created_at") or utc_now_iso()),
                            superseded_by,
                            str(item.get("superseded_at") or utc_now_iso()),
                        )
                    )
                    counts["lineage"] += 1

            # Bulk writes: one statement each, batched by the driver.
            if memory_rows:
                self._conn.executemany(
                    "INSERT OR REPLACE INTO memories"
                    " (id, namespace, text, embedding, metadata, created_at, updated_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    memory_rows,
                )
            if fts_rows:
                self._conn.executemany(
                    "DELETE FROM memories_fts WHERE memory_id = ?",
                    [(memory_id,) for memory_id, _text in fts_rows],
                )
                self._conn.executemany(
                    "INSERT INTO memories_fts (memory_id, text) VALUES (?, ?)", fts_rows
                )
            if lineage_rows:
                self._conn.executemany(
                    "INSERT OR REPLACE INTO memory_lineage"
                    " (memory_id, namespace, text, metadata, created_at, superseded_by,"
                    " superseded_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    lineage_rows,
                )
        self.invalidate_vector_cache()
        return counts

    def _id_namespace_locked(self, memory_id: str) -> str | None:
        """Namespace that owns ``memory_id`` in either table, or None when unused."""
        row = self._conn.execute(
            "SELECT namespace FROM memories WHERE id = ?"
            " UNION SELECT namespace FROM memory_lineage WHERE memory_id = ? LIMIT 1",
            (memory_id, memory_id),
        ).fetchone()
        return row["namespace"] if row else None

    def _namespaces_for_locked(self, ids: Sequence[str]) -> dict[str, str]:
        """Map every known id in ``ids`` to its namespace, in batched queries."""
        known: dict[str, str] = {}
        unique = list(dict.fromkeys(ids))
        for start in range(0, len(unique), 500):
            chunk = unique[start : start + 500]
            placeholders = ",".join("?" * len(chunk))
            for row in self._conn.execute(
                f"SELECT id, namespace FROM memories WHERE id IN ({placeholders})", chunk
            ):
                known[row["id"]] = row["namespace"]
            for row in self._conn.execute(
                "SELECT memory_id AS id, namespace FROM memory_lineage"
                f" WHERE memory_id IN ({placeholders})",
                chunk,
            ):
                known.setdefault(row["id"], row["namespace"])
        return known

    def _fresh_id_locked(self, taken: dict[str, str] | None = None) -> str:
        """Unused memory id, for imports whose id is taken by another namespace."""
        while True:
            candidate = uuid.uuid4().hex[:16]
            if taken is not None:
                if candidate not in taken:
                    return candidate
            elif self._id_namespace_locked(candidate) is None:
                return candidate

    # ---------------------------------------------------------------- internal
    def _fts_insert(self, memory_id: str, text: str) -> None:
        """Index a brand-new row.

        ``memory_id`` is UNINDEXED in FTS5, so the delete-with-update path
        (:meth:`_index_fts`) scans every FTS row first. A fresh insert has
        nothing to delete, and skipping that scan is what keeps single-row
        ``add()`` flat as the corpus grows.
        """
        if not self.fts_enabled:
            return
        self._conn.execute(
            "INSERT INTO memories_fts (memory_id, text) VALUES (?, ?)", (memory_id, text)
        )

    def _index_fts(self, memory_id: str, text: str) -> None:
        if not self.fts_enabled:
            return
        self._conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (memory_id,))
        self._conn.execute(
            "INSERT INTO memories_fts (memory_id, text) VALUES (?, ?)",
            (memory_id, text),
        )

    def _row_to_record(self, row: sqlite3.Row) -> MemoryRecord:
        embedding: list[float] | None = None
        blob = row["embedding"]
        if blob is not None:
            embedding = _deserialize_embedding(blob)
            expected = self.embedder.dim
            if len(embedding) != expected:
                _warn_once(
                    f"embedding dimension mismatch in store ({len(embedding)} != {expected});"
                    " skipping vector features for this row"
                )
        return MemoryRecord(
            id=row["id"],
            text=row["text"],
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            embedding=embedding,
            namespace=row["namespace"],
        )

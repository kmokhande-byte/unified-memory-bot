"""unified-memory-bot: a unified, selective vector memory layer for AI tools.

Public surface::

    from src import UnifiedMemoryBot
    bot = UnifiedMemoryBot(db_path="./memory.db")
    bot.add_memory("User prefers dark mode editors")
    bot.search_memory("editor theme")

Modules:
    store:      SQLite storage, embeddings, FTS5 + vector primitives
    extractor:  LLM fact-extraction gate with offline fallback
    resolver:   ADD / UPDATE / DELETE / SKIP conflict resolution
    retriever:  selective hybrid retrieval with cutoff and recency weighting
    server:     FastAPI REST API + MCP stdio server
"""

from __future__ import annotations

from .extractor import ExtractedFact, ExtractionResult, FactExtractor
from .resolver import Action, ConflictResolver, Resolution, scopes_differ
from .retriever import MemoryRetriever, RetrievedMemory, RetrieverConfig
from .server import MCPServer, UnifiedMemoryBot, create_app, get_app
from .store import (
    DEFAULT_NAMESPACE,
    FastEmbedEmbedder,
    HashingEmbedder,
    MemoryRecord,
    MemoryStore,
    sanitize_fts_query,
    validate_namespace,
)

__version__ = "1.1.0"

__all__ = [
    "DEFAULT_NAMESPACE",
    "Action",
    "ConflictResolver",
    "ExtractedFact",
    "ExtractionResult",
    "FactExtractor",
    "FastEmbedEmbedder",
    "HashingEmbedder",
    "MCPServer",
    "MemoryRecord",
    "MemoryRetriever",
    "MemoryStore",
    "Resolution",
    "RetrievedMemory",
    "RetrieverConfig",
    "UnifiedMemoryBot",
    "__version__",
    "create_app",
    "get_app",
    "sanitize_fts_query",
    "scopes_differ",
    "validate_namespace",
]

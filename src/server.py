"""Unified memory service: FastAPI REST API plus MCP stdio and HTTP transports.

Both surfaces share one :class:`UnifiedMemoryBot`, which wires the extractor,
resolver, store and retriever together, so a coding agent, a web chat and a
CLI all read and write the same memory database. Facts are partitioned by
``namespace`` (default ``"default"``), so unrelated projects or users can share
one database safely.

Importing this module has no side effects: no ``.env`` loading, no database
access and no app construction. Entry points build what they need:

Run the REST API (binds loopback by default; pass ``--host 0.0.0.0`` in a
container)::

    python -m src.server --port 8000

or with uvicorn's factory support::

    uvicorn src.server:get_app --factory --host 127.0.0.1 --port 8000

Run the MCP server over stdio (newline-delimited JSON-RPC 2.0)::

    python -m src.server --mcp

The same MCP handler is exposed over the Streamable HTTP transport at
``POST /mcp`` when the REST server runs.

MCP client configuration example::

    {"mcpServers": {"memory": {"command": "python", "args": ["-m", "src.server", "--mcp"]}}}

Security defaults: ``Origin`` headers, when present, must match
``UMEMB_ALLOWED_ORIGINS`` (localhost by default) to block DNS rebinding. When
``UMEMB_API_KEY`` is set, every route except ``GET /healthz`` requires
``Authorization: Bearer <key>``.

Error contract (REST): ``{"error": {"code": "...", "message": "...", "details": {...}}}``.
"""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import re
import sys
import uuid
from collections.abc import Iterator, Sequence
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi import Path as ApiPath
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from .extractor import ExtractedFact, FactExtractor, Turn
from .resolver import Action, ConflictResolver, Resolution
from .retriever import MemoryRetriever, RetrieverConfig
from .store import (
    DEFAULT_NAMESPACE,
    MemoryRecord,
    MemoryStore,
    get_embedder_from_env,
    validate_namespace,
)

from .ui import render_ui_html


__all__ = [
    "APISecurityMiddleware",
    "AddMemoryRequest",
    "AddOutcome",
    "ConversationRequest",
    "ConversationResponse",
    "LineageResponse",
    "MCPServer",
    "UnifiedMemoryBot",
    "create_app",
    "get_app",
    "load_env_file",
    "main",
    "parse_allowed_origins",
]

logger = logging.getLogger("unified_memory")

SERVER_NAME = "unified-memory-bot"
SERVER_VERSION = "1.2.0"
MCP_PROTOCOL_VERSION = "2024-11-05"

#: Self-contained landing page (no CDN assets) served at ``GET /``.
_LANDING_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>unified-memory-bot</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font: 16px/1.55 system-ui, -apple-system, Segoe UI, sans-serif;
         max-width: 46rem; margin: 3rem auto; padding: 0 1.25rem; }}
  code, pre {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.9em; }}
  code {{ overflow-wrap: anywhere; }}
  p code {{ white-space: nowrap; }}
  pre {{ background: rgba(127,127,127,.14); padding: 0.9rem; border-radius: 8px; overflow-x: auto; }}
  a {{ color: #2563eb; }}
  .muted {{ opacity: .7; }}
</style>
</head>
<body>
<h1>unified-memory-bot</h1>
<p class="muted">Selective vector + keyword memory for AI tools. Version {version}.</p>
<ul>
  <li><a href="/ui">Memory Explorer UI</a> (Search &amp; Lineage Inspector)</li>
  <li><a href="/docs">API docs</a> (Swagger UI)</li>
  <li><a href="/openapi.json">OpenAPI schema</a></li>
  <li><a href="/healthz">Health and stats</a></li>
</ul>
<h2>Try it</h2>
<pre>curl -s localhost:8000/memories -H 'content-type: application/json' \\
  -d '{{"text": "User prefers dark mode editors"}}'
curl -s 'localhost:8000/memories/search?q=dark+mode'</pre>
<h2>Use it from an MCP client</h2>
<pre>{{"mcpServers": {{"memory": {{"command": "umemb", "args": ["mcp"]}}}}}}</pre>
<p class="muted">Namespaces keep projects isolated: pass <code>?namespace=my-project</code>.
Set <code>UMEMB_API_KEY</code> to require bearer auth on every route except <code>/healthz</code>.</p>
</body>
</html>
"""

#: Namespace shape accepted by HTTP query params and request bodies.
NAMESPACE_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"

#: Origin hosts accepted when ``UMEMB_ALLOWED_ORIGINS`` is not set.
DEFAULT_ALLOWED_ORIGIN_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


# --------------------------------------------------------------------- logging
#: Guards one-time logging setup without touching logger attributes.
_LOGGING_CONFIGURED = False

#: Request id of the request currently executing in this task/context.
_request_id_var: ContextVar[str] = ContextVar("umemb_request_id", default="")


class JsonLogFormatter(logging.Formatter):
    """Minimal structured (one JSON object per line) log formatter."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        request_id = getattr(record, "request_id", None)
        if request_id:
            payload["request_id"] = request_id
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload)


class RequestIdFilter(logging.Filter):
    """Copy the ContextVar request id onto log records.

    One persistent filter reads a ``ContextVar``, so concurrent async
    requests never see each other's request id (as a root-logger filter
    attached per request would).
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if not getattr(record, "request_id", None):
            record.request_id = _request_id_var.get()
        return True


def configure_logging(level: str | None = None) -> None:
    """Install JSON logging once (respects LOG_LEVEL)."""
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonLogFormatter())
    handler.addFilter(RequestIdFilter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel((level or os.environ.get("LOG_LEVEL", "INFO")).upper())
    _LOGGING_CONFIGURED = True


def _redirect_stdout_handlers_to_stderr() -> None:
    """Move any root log handler bound to stdout over to stderr.

    The MCP protocol owns stdout; a handler added by a library or an
    embedding of this server must never interleave log lines with JSON-RPC.
    """
    for handler in logging.getLogger().handlers:
        stream = getattr(handler, "stream", None)
        if isinstance(handler, logging.StreamHandler) and stream is sys.stdout:
            handler.setStream(sys.stderr)  # type: ignore[attr-defined]


def load_env_file(path: str = ".env") -> None:
    """Load ``KEY=VALUE`` pairs from a .env file without overriding real env vars.

    Keeps the project dependency-free (no python-dotenv) while making
    ``.env.example`` actionable. Missing files are ignored.
    """
    env_path = Path(path)
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


# ---------------------------------------------------------------------- models
class AddOutcome(BaseModel):
    """Result of adding one fact through the resolver."""

    model_config = ConfigDict(extra="forbid")

    action: Action
    reason: str
    namespace: str = DEFAULT_NAMESPACE
    memory: dict[str, Any] | None = None
    removed_ids: list[str] = Field(default_factory=list)
    superseded_by: str | None = None

    @classmethod
    def from_resolution(cls, resolution: Resolution, record: MemoryRecord | None) -> AddOutcome:
        return cls(
            action=resolution.action,
            reason=resolution.reason,
            namespace=resolution.namespace,
            memory=record.to_dict() if record else None,
            removed_ids=resolution.removed_ids,
            superseded_by=resolution.superseded_by,
        )


class AddMemoryRequest(BaseModel):
    """Body for ``POST /memories``."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "text": "User migrated the billing service to Postgres",
                    "namespace": "acme-api",
                    "metadata": {"source": "chat", "category": "decision"},
                    "extract": False,
                }
            ]
        },
    )

    text: str = Field(min_length=1, max_length=4000, description="Atomic fact text")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Free-form metadata")
    extract: bool = Field(
        default=False,
        description="Run the fact-extraction gate on `text` first (drops noise)",
    )
    namespace: str = Field(
        default=DEFAULT_NAMESPACE,
        max_length=64,
        pattern=NAMESPACE_PATTERN,
        description="Isolation partition for this fact",
    )


class ConversationRequest(BaseModel):
    """Body for ``POST /memories/conversation``."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "turns": [
                        "I use MySQL for all my side projects.",
                        "ok",
                        "We migrated to Postgres last weekend.",
                    ],
                    "namespace": "acme-api",
                    "metadata": {"source": "chat"},
                },
                {
                    "turns": [
                        {"role": "user", "content": "The edge gateway runs on Azure IoT Edge."},
                        {"role": "assistant", "content": "makes sense"},
                    ],
                    "namespace": "default",
                },
            ]
        },
    )

    turns: list[str | Turn] = Field(min_length=1, description="Conversation turns")
    metadata: dict[str, Any] = Field(default_factory=dict)
    namespace: str = Field(
        default=DEFAULT_NAMESPACE,
        max_length=64,
        pattern=NAMESPACE_PATTERN,
        description="Isolation partition for extracted facts",
    )


class ConversationResponse(BaseModel):
    """Result of ingesting a conversation."""

    extracted: int
    results: list[AddOutcome]


class LineageResponse(BaseModel):
    """Supersession chain around one memory id (``GET /memories/{id}/lineage``).

    ``id`` may be either a superseded memory or the memory that replaced it;
    both return the same chain, newest first.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "id": "6f1c0a9b7d2e4f31",
                    "namespace": "acme-api",
                    "count": 1,
                    "results": [
                        {
                            "memory_id": "0b9f2a7c41d8e563",
                            "namespace": "acme-api",
                            "text": "I use MySQL for all my side projects.",
                            "metadata": {"superseded_reason": "superseded"},
                            "created_at": "2026-12-10T07:21:00+00:00",
                            "superseded_by": "6f1c0a9b7d2e4f31",
                            "superseded_at": "2026-12-10T07:25:31+00:00",
                        }
                    ],
                }
            ]
        }
    )

    id: str
    namespace: str
    count: int
    results: list[dict[str, Any]]


# ------------------------------------------------------------------------- bot
class UnifiedMemoryBot:
    """Facade over store, extractor, resolver and retriever.

    Args:
        db_path: SQLite path (``":memory:"`` supported). Defaults to
            ``UMEMB_DB_PATH`` or ``~/.unified-memory-bot/memory.db``.
        store/embedder/extractor/resolver/retriever: Optional pre-built parts
            (tests inject a mock extractor or in-memory store).
    """

    def __init__(
        self,
        db_path: str | None = None,
        store: MemoryStore | None = None,
        embedder: Any | None = None,
        extractor: FactExtractor | None = None,
        resolver: ConflictResolver | None = None,
        retriever: MemoryRetriever | None = None,
        retriever_config: RetrieverConfig | None = None,
    ) -> None:
        self.store = store or MemoryStore(db_path=db_path, embedder=embedder or get_embedder_from_env())
        self.extractor = extractor or FactExtractor()
        self.resolver = resolver or ConflictResolver(self.store)
        self.retriever = retriever or MemoryRetriever(self.store, retriever_config or RetrieverConfig.from_env())

    # ------------------------------------------------------------------ writes
    def add_memory(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
        namespace: str = DEFAULT_NAMESPACE,
    ) -> AddOutcome:
        """Add one fact to ``namespace``, resolving conflicts with existing memories."""
        text = (text or "").strip()
        if not text:
            raise ValueError("text must be a non-empty string")
        fact = ExtractedFact(text=text, category=(metadata or {}).get("category", "fact"))
        resolution, record = self.resolver.apply(fact, metadata, namespace=namespace)
        logger.info(
            "add_memory action=%s namespace=%s memory_id=%s",
            resolution.action.value,
            resolution.namespace,
            resolution.result_id,
        )
        return AddOutcome.from_resolution(resolution, record)

    def add_conversation(
        self,
        turns: Sequence[str | dict[str, Any] | Turn],
        metadata: dict[str, Any] | None = None,
        namespace: str = DEFAULT_NAMESPACE,
    ) -> list[AddOutcome]:
        """Run the extraction gate over conversation turns, then resolve each fact."""
        result = self.extractor.extract(turns)
        outcomes: list[AddOutcome] = []
        for fact in result.facts:
            fact_metadata = dict(metadata or {})
            fact_metadata.setdefault("source", "conversation")
            fact_metadata.setdefault("extraction_mode", result.mode)
            resolution, record = self.resolver.apply(fact, fact_metadata, namespace=namespace)
            outcomes.append(AddOutcome.from_resolution(resolution, record))
        logger.info(
            "add_conversation namespace=%s turns=%d extracted=%d stored=%d",
            namespace,
            len(turns),
            len(result.facts),
            sum(1 for outcome in outcomes if outcome.action is not Action.SKIP),
        )
        return outcomes

    def delete_memory(self, memory_id: str, namespace: str = DEFAULT_NAMESPACE) -> bool:
        """Delete a memory by id inside ``namespace``."""
        return self.store.delete(memory_id, namespace=namespace)

    # ------------------------------------------------------------------- reads
    def search_memory(
        self,
        query: str,
        limit: int = 5,
        min_similarity: float | None = None,
        namespace: str = DEFAULT_NAMESPACE,
    ) -> list[dict[str, Any]]:
        """Hybrid semantic + keyword search within ``namespace``."""
        hits = self.retriever.search(
            query, limit=limit, min_similarity=min_similarity, namespace=namespace
        )
        return [hit.to_dict() for hit in hits]

    def list_memories(
        self,
        limit: int = 100,
        offset: int = 0,
        namespace: str = DEFAULT_NAMESPACE,
    ) -> list[dict[str, Any]]:
        """List memories in ``namespace``, newest-first."""
        return [
            record.to_dict()
            for record in self.store.list_memories(
                limit=limit, offset=offset, namespace=namespace
            )
        ]

    def get_memory(
        self, memory_id: str, namespace: str = DEFAULT_NAMESPACE
    ) -> dict[str, Any] | None:
        """Fetch one memory from ``namespace`` by id."""
        record = self.store.get(memory_id, namespace=namespace)
        return record.to_dict() if record else None

    def memory_lineage(
        self,
        memory_id: str,
        namespace: str = DEFAULT_NAMESPACE,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Supersession chain for one memory id, following links in both directions."""
        return self.store.lineage_chain(memory_id, namespace=namespace, limit=limit)

    def lineage_entry(
        self, memory_id: str, namespace: str = DEFAULT_NAMESPACE
    ) -> dict[str, Any] | None:
        """Lineage row for one superseded memory id, or None."""
        return self.store.lineage_entry(memory_id, namespace=namespace)

    # -------------------------------------------------------- backup / restore
    def export_memories(
        self, namespace: str = DEFAULT_NAMESPACE, include_embeddings: bool = True
    ) -> list[dict[str, Any]]:
        """Portable JSONL-ready records for ``namespace`` (active + lineage)."""
        return self.store.export_records(namespace, include_embeddings=include_embeddings)

    def import_memories(
        self, records: Sequence[dict[str, Any]], namespace: str | None = None
    ) -> dict[str, int]:
        """Restore :meth:`export_memories` records atomically."""
        return self.store.import_records(records, namespace=namespace)

    def memory_context(
        self,
        query: str,
        limit: int = 5,
        max_chars: int = 2000,
        min_similarity: float | None = None,
        namespace: str = DEFAULT_NAMESPACE,
    ) -> str:
        """Render selected memories from ``namespace`` as a context block."""
        return self.retriever.build_context(
            query,
            limit=limit,
            max_chars=max_chars,
            min_similarity=min_similarity,
            namespace=namespace,
        )


_bot: UnifiedMemoryBot | None = None


def get_bot() -> UnifiedMemoryBot:
    """Process-wide bot singleton (shared by REST and MCP entry points)."""
    global _bot
    if _bot is None:
        configure_logging()
        _bot = UnifiedMemoryBot()
    return _bot


# ------------------------------------------------------------------------- REST
#: Client-supplied request ids are reflected into a response header, so only
#: this shape is echoed; anything else is replaced with a generated id.
_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")

#: Body caps: JSON-RPC messages are small, backup imports are not.
DEFAULT_MCP_BODY_BYTES = 1024 * 1024
DEFAULT_IMPORT_BODY_BYTES = 64 * 1024 * 1024


class BodyTooLarge(Exception):
    """Request body exceeded the configured cap (answered with HTTP 413)."""


def _body_limit(env_name: str, default: int) -> int:
    """Read a positive byte limit from the environment, failing loudly."""
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{env_name} must be a positive integer number of bytes (got {raw!r})") from exc
    if value <= 0:
        raise ValueError(f"{env_name} must be greater than zero (got {value})")
    return value


async def _read_body_capped(request: Request, limit: int) -> bytes:
    """Read a request body, refusing to buffer more than ``limit`` bytes."""
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            declared_bytes = int(declared)
        except ValueError as exc:
            raise ValueError(f"invalid Content-Length header: {declared!r}") from exc
        if declared_bytes > limit:
            raise BodyTooLarge(f"request body exceeds the {limit} byte limit")
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            raise BodyTooLarge(f"request body exceeds the {limit} byte limit")
        chunks.append(chunk)
    return b"".join(chunks)


class RequestIdMiddleware(BaseHTTPMiddleware):
    """Attach a request id to logs and the ``X-Request-Id`` response header.

    Unhandled errors become the documented JSON error envelope (never a raw
    traceback) and still carry the header, so a client can quote the id.
    """

    async def dispatch(self, request: Request, call_next):  # type: ignore[override]
        incoming = request.headers.get("x-request-id", "")
        request_id = incoming if _REQUEST_ID_RE.fullmatch(incoming) else uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        token = _request_id_var.set(request_id)
        try:
            try:
                response = await call_next(request)
            except Exception:
                logger.exception("unhandled error")
                response = _error(
                    500,
                    "internal_error",
                    "unexpected server error; the request id is in the server log",
                    {"request_id": request_id},
                )
        finally:
            _request_id_var.reset(token)
        response.headers["X-Request-Id"] = request_id
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        return response


def _error(status_code: int, code: str, message: str, details: dict[str, Any] | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "details": details or {}}},
    )


def _jsonrpc_error(
    status_code: int, code: int, message: str, request_id: Any = None
) -> JSONResponse:
    """JSON-RPC 2.0 error envelope for transport-level failures on ``/mcp``."""
    return JSONResponse(
        status_code=status_code,
        media_type="application/json",
        content={"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}},
    )


def parse_allowed_origins(value: str | None) -> list[str] | None:
    """Parse ``UMEMB_ALLOWED_ORIGINS`` into normalized origins.

    Returns ``None`` when the variable is unset or empty, which selects the
    localhost-only default set (``http://localhost:<port>`` and the loopback
    literals, any port).
    """
    if value is None or not value.strip():
        return None
    origins = [origin.strip().rstrip("/").lower() for origin in value.split(",")]
    return [origin for origin in origins if origin]


def _tokens_equal(provided: str, expected: str) -> bool:
    """Constant-time comparison that tolerates non-ASCII input."""
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


class APISecurityMiddleware:
    """Origin allow-list (DNS-rebinding guard) plus optional bearer auth.

    The middleware is a plain ASGI callable so streamed responses (JSONL
    export) pass through untouched.

    Args:
        app: Downstream ASGI application.
        api_key: When set, every request except ``GET /healthz`` must send
            ``Authorization: Bearer <api_key>``.
        allowed_origins: Explicit origins to accept; ``None`` allows loopback
            hosts on any port. Requests without an ``Origin`` header (CLI and
            server-to-server clients) are always allowed.
    """

    def __init__(
        self,
        app: ASGIApp,
        api_key: str | None = None,
        allowed_origins: list[str] | None = None,
    ) -> None:
        self.app = app
        self.api_key = (api_key or "").strip() or None
        self.allowed_origins = allowed_origins

    def _origin_allowed(self, origin: str) -> bool:
        normalized = origin.strip().rstrip("/").lower()
        if self.allowed_origins is None:
            parts = urlsplit(normalized)
            return parts.scheme in {"http", "https"} and (
                parts.hostname or ""
            ) in DEFAULT_ALLOWED_ORIGIN_HOSTS
        return normalized in self.allowed_origins

    @staticmethod
    def _auth_exempt(scope: Scope) -> bool:
        return (
            scope.get("path") in {"/healthz", "/ui", "/dashboard"}
            and scope.get("method", "").upper() == "GET"
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope, receive=receive)
        origin = request.headers.get("origin")
        if origin and not self._origin_allowed(origin):
            response = _error(
                403,
                "origin_not_allowed",
                f"origin {origin!r} is not allowed",
                {"origin": origin},
            )
            await response(scope, receive, send)
            return
        if self.api_key is not None and not self._auth_exempt(scope):
            scheme, _, token = request.headers.get("authorization", "").partition(" ")
            if scheme.lower() != "bearer" or not _tokens_equal(token.strip(), self.api_key):
                response = _error(
                    401,
                    "unauthorized",
                    "missing or invalid bearer token",
                )
                response.headers["WWW-Authenticate"] = 'Bearer realm="unified-memory-bot"'
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def _namespace_query(description: str = "Isolation partition to query") -> Any:
    """Reusable FastAPI query parameter for namespaces."""
    return Query(default=DEFAULT_NAMESPACE, max_length=64, pattern=NAMESPACE_PATTERN, description=description)


def create_app(bot: UnifiedMemoryBot | None = None) -> FastAPI:
    """Build the FastAPI application (a custom bot can be injected).

    Reads ``UMEMB_API_KEY`` and ``UMEMB_ALLOWED_ORIGINS`` when the app is
    built, so tests and embedders can configure security per instance.
    """
    configure_logging()
    application = FastAPI(
        title="unified-memory-bot",
        version=SERVER_VERSION,
        description="Selective, unified vector + keyword memory layer for AI tools.",
    )
    # Added first so RequestIdMiddleware wraps it: rejected requests still log
    # and carry an X-Request-Id.
    application.add_middleware(
        APISecurityMiddleware,
        api_key=os.environ.get("UMEMB_API_KEY", ""),
        allowed_origins=parse_allowed_origins(os.environ.get("UMEMB_ALLOWED_ORIGINS")),
    )
    application.add_middleware(RequestIdMiddleware)

    def _bot_dependency() -> UnifiedMemoryBot:
        return bot or get_bot()

    # Bind the dependency once: FastAPI accepts a pre-built Depends object as a
    # default, which keeps the endpoint signatures free of call expressions.
    bot_dependency = Depends(_bot_dependency)

    @application.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        code = "not_found" if exc.status_code == status.HTTP_404_NOT_FOUND else "http_error"
        if isinstance(exc.detail, dict):
            return _error(exc.status_code, str(exc.detail.get("code", code)), str(exc.detail.get("message", "")), exc.detail)
        return _error(exc.status_code, code, str(exc.detail))

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return _error(422, "validation_error", "request validation failed", {"errors": exc.errors()})

    @application.exception_handler(ValueError)
    async def value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
        return _error(400, "invalid_argument", str(exc))

    @application.exception_handler(TypeError)
    async def type_error_handler(_request: Request, exc: TypeError) -> JSONResponse:
        return _error(400, "invalid_argument", str(exc))

    @application.exception_handler(BodyTooLarge)
    async def body_too_large_handler(_request: Request, exc: BodyTooLarge) -> JSONResponse:
        return _error(413, "payload_too_large", str(exc))

    @application.get("/", include_in_schema=False, response_class=HTMLResponse)
    def index() -> HTMLResponse:
        """Human-friendly landing page, so opening the service URL is useful."""
        return HTMLResponse(_LANDING_PAGE.format(version=SERVER_VERSION))

    @application.get("/ui", include_in_schema=False, response_class=HTMLResponse)
    @application.get(
        "/dashboard", include_in_schema=False, response_class=HTMLResponse
    )
    def ui_explorer() -> HTMLResponse:
        """Interactive Memory Explorer UI (search & lineage inspector)."""
        return HTMLResponse(render_ui_html(SERVER_VERSION))

    @application.get("/healthz", tags=["system"])
    def healthz(memory: UnifiedMemoryBot = bot_dependency) -> dict[str, Any]:
        """Liveness/readiness probe with store stats (all namespaces)."""
        return {
            "status": "ok",
            "version": SERVER_VERSION,
            "extractor_mode": memory.extractor.resolved_mode,
            "fts5": memory.store.fts_enabled,
            "memories": memory.store.count(),
        }

    @application.get("/stats", tags=["system"])
    def stats(
        namespace: str | None = None,
        memory: UnifiedMemoryBot = bot_dependency,
    ) -> dict[str, Any]:
        """Return store, lineage, namespace, and storage statistics."""
        data = memory.store.stats(namespace=namespace)
        data["version"] = SERVER_VERSION
        data["extractor_mode"] = memory.extractor.resolved_mode
        return data

    @application.post(
        "/mcp",
        tags=["mcp"],
        summary="MCP Streamable HTTP transport",
        response_model=None,
    )
    async def mcp_http(request: Request, memory: UnifiedMemoryBot = bot_dependency) -> Response:
        """MCP Streamable HTTP transport: one JSON-RPC 2.0 message per request.

        Requests (messages with an ``id``) get ``200`` and a single JSON-RPC
        response. Notifications (no ``id``, e.g. ``notifications/initialized``)
        get ``202`` with an empty body. The handler is the same
        :class:`MCPServer` used by ``--mcp`` stdio mode, so tool behaviour is
        identical on both transports.
        """
        try:
            raw = await _read_body_capped(
                request, _body_limit("UMEMB_MAX_MCP_BODY_BYTES", DEFAULT_MCP_BODY_BYTES)
            )
        except BodyTooLarge as exc:
            return _jsonrpc_error(413, -32600, str(exc))
        except ValueError as exc:
            return _jsonrpc_error(400, -32700, f"parse error: {exc}")
        try:
            message = json.loads(raw or b"null")
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            return _jsonrpc_error(400, -32700, f"parse error: {exc}")
        if not isinstance(message, dict):
            return _jsonrpc_error(400, -32600, "body must be a JSON-RPC 2.0 object")
        if message.get("jsonrpc") != "2.0":
            return _jsonrpc_error(400, -32600, "jsonrpc must be '2.0'", message.get("id"))

        # Tool calls hit SQLite and the embedder (pure CPU): run them on the
        # threadpool so one slow tool call cannot stall the event loop and every
        # other request, exactly like the sync endpoints already do.
        payload = await run_in_threadpool(MCPServer(memory).handle, message)
        if payload is None:
            return Response(status_code=status.HTTP_202_ACCEPTED)
        return JSONResponse(payload, media_type="application/json")

    @application.post("/memories", response_model=AddOutcome, status_code=status.HTTP_201_CREATED, tags=["memory"])
    def add_memory(
        payload: AddMemoryRequest,
        response: Response,
        memory: UnifiedMemoryBot = bot_dependency,
    ) -> AddOutcome:
        """Add an atomic fact (optionally passing it through the extraction gate)."""
        metadata = dict(payload.metadata)
        if payload.extract:
            outcomes = memory.add_conversation([payload.text], metadata, namespace=payload.namespace)
            if not outcomes:
                response.status_code = status.HTTP_200_OK
                return AddOutcome(
                    action=Action.SKIP,
                    reason="no durable fact found in text",
                    namespace=payload.namespace,
                    memory=None,
                )
            outcome = outcomes[0]
        else:
            outcome = memory.add_memory(payload.text, metadata, namespace=payload.namespace)
        if outcome.action is Action.SKIP:
            response.status_code = status.HTTP_200_OK
        return outcome

    @application.post(
        "/memories/conversation",
        response_model=ConversationResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["memory"],
    )
    def add_conversation(
        payload: ConversationRequest,
        memory: UnifiedMemoryBot = bot_dependency,
    ) -> ConversationResponse:
        """Extract durable facts from conversation turns and store them."""
        outcomes = memory.add_conversation(
            payload.turns, payload.metadata, namespace=payload.namespace
        )
        return ConversationResponse(extracted=len(outcomes), results=outcomes)

    @application.get("/memories/search", tags=["memory"])
    def search_memory(
        q: str = Query(min_length=1, description="Search query"),
        limit: int = Query(default=5, ge=1, le=50),
        min_similarity: float | None = Query(default=None, ge=0.0, le=1.0),
        namespace: str = _namespace_query(),
        memory: UnifiedMemoryBot = bot_dependency,
    ) -> dict[str, Any]:
        """Hybrid semantic + keyword search with cutoff and recency weighting."""
        hits = memory.search_memory(
            q, limit=limit, min_similarity=min_similarity, namespace=namespace
        )
        return {"query": q, "namespace": namespace, "count": len(hits), "results": hits}

    @application.get("/memories", tags=["memory"])
    def list_memories(
        limit: int = Query(default=100, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
        namespace: str = _namespace_query(),
        memory: UnifiedMemoryBot = bot_dependency,
    ) -> dict[str, Any]:
        """List memories in a namespace, newest-first."""
        records = memory.list_memories(limit=limit, offset=offset, namespace=namespace)
        return {
            "namespace": namespace,
            "count": len(records),
            "total": memory.store.count(namespace),
            "results": records,
        }

    @application.get("/memories/export", tags=["backup"])
    def export_memories(
        namespace: str = _namespace_query("Namespace to export"),
        include_embeddings: bool = Query(
            default=True,
            description="Include stored vectors (larger; import can recompute them)",
        ),
        memory: UnifiedMemoryBot = bot_dependency,
    ) -> StreamingResponse:
        """Stream one namespace as JSONL: active memories, then lineage rows.

        Pipe it to a file to back up or migrate:

        ``curl -sN 'http://localhost:8000/memories/export?namespace=acme-api' > acme-api.jsonl``
        """
        records = memory.export_memories(namespace, include_embeddings=include_embeddings)

        def _lines() -> Iterator[str]:
            for record in records:
                yield json.dumps(record, sort_keys=True) + "\n"

        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        return StreamingResponse(
            _lines(),
            media_type="application/x-ndjson",
            headers={
                "Content-Disposition": f'attachment; filename="{namespace}-{stamp}.jsonl"',
                "X-Memory-Count": str(len(records)),
            },
        )

    @application.post("/memories/import", tags=["backup"])
    async def import_memories(
        request: Request,
        namespace: str | None = Query(
            default=None,
            max_length=64,
            pattern=NAMESPACE_PATTERN,
            description="Retarget every imported record into this namespace "
            "(migration). Omit to keep the namespaces stored in the file.",
        ),
        memory: UnifiedMemoryBot = bot_dependency,
    ) -> dict[str, Any]:
        """Import JSONL (one record per line) produced by ``GET /memories/export``.

        The whole file is validated first and written in one transaction: a
        malformed line returns ``400`` with its line number and imports nothing.
        Rows in other namespaces are never moved or overwritten: an id already
        used elsewhere in this database is remapped, with intra-batch
        ``superseded_by`` links kept consistent. Re-importing into a namespace
        a row already lives in keeps its id, so replays stay idempotent.
        """
        raw = await _read_body_capped(
            request, _body_limit("UMEMB_MAX_IMPORT_BODY_BYTES", DEFAULT_IMPORT_BODY_BYTES)
        )
        try:
            text = raw.decode("utf-8", errors="strict") if raw else ""
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"request body is not valid UTF-8 (bad byte at offset {exc.start})"
            ) from exc
        records: list[dict[str, Any]] = []
        for line_no, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_no}: invalid JSON ({exc.msg})") from exc
            if not isinstance(item, dict):
                raise TypeError(f"line {line_no}: expected a JSON object")
            records.append(item)
        if not records:
            raise ValueError("request body contains no JSONL records")
        counts = await run_in_threadpool(memory.import_memories, records, namespace=namespace)
        return {"namespace": namespace, "records": len(records), **counts}

    @application.get("/memories/{memory_id}/lineage", response_model=LineageResponse, tags=["memory"])
    def memory_lineage(
        memory_id: str = ApiPath(
            description="Memory id whose superseded history to read",
            examples=["6f1c0a9b7d2e4f31"],
        ),
        namespace: str = _namespace_query(),
        memory: UnifiedMemoryBot = bot_dependency,
    ) -> LineageResponse:
        """Superseded memories that ``memory_id`` replaced, with their history."""
        entries = memory.memory_lineage(memory_id, namespace=namespace)
        return LineageResponse(
            id=memory_id, namespace=namespace, count=len(entries), results=entries
        )

    @application.get("/memories/{memory_id}", tags=["memory"])
    def get_memory(
        memory_id: str,
        namespace: str = _namespace_query(),
        memory: UnifiedMemoryBot = bot_dependency,
    ) -> dict[str, Any]:
        """Fetch one memory by id from a namespace (superseded ids report their lineage)."""
        record = memory.get_memory(memory_id, namespace=namespace)
        if record is not None:
            return record
        entry = memory.lineage_entry(memory_id, namespace=namespace)
        if entry is not None:
            return {
                "id": entry["memory_id"],
                "namespace": entry["namespace"],
                "text": entry["text"],
                "metadata": entry["metadata"],
                "created_at": entry["created_at"],
                "status": "superseded",
                "superseded_by": entry["superseded_by"],
                "superseded_at": entry["superseded_at"],
            }
        raise HTTPException(
            status_code=404,
            detail={
                "code": "not_found",
                "message": f"memory {memory_id} not found in namespace '{namespace}'",
            },
        )

    @application.delete("/memories/{memory_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["memory"])
    def delete_memory(
        memory_id: str,
        namespace: str = _namespace_query(),
        memory: UnifiedMemoryBot = bot_dependency,
    ) -> Response:
        """Delete one memory by id from a namespace."""
        if not memory.delete_memory(memory_id, namespace=namespace):
            raise HTTPException(
                status_code=404,
                detail={
                    "code": "not_found",
                    "message": f"memory {memory_id} not found in namespace '{namespace}'",
                },
            )
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return application


_app: FastAPI | None = None


def get_app() -> FastAPI:
    """Build (once) and return the application for uvicorn's ``--factory`` mode.

    Deferred so that importing ``src.server`` does not touch the environment,
    filesystem or database.
    """
    global _app
    if _app is None:
        load_env_file()
        _app = create_app()
    return _app


# -------------------------------------------------------------------------- MCP
#: JSON-schema fragment shared by every MCP tool that touches a namespace.
NAMESPACE_SCHEMA: dict[str, Any] = {
    "type": "string",
    "description": "Isolation partition (default 'default')",
    "default": DEFAULT_NAMESPACE,
    "pattern": NAMESPACE_PATTERN,
    "maxLength": 64,
}

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "add_memory",
        "description": (
            "Store one durable atomic fact (preference, decision, project state) in a namespace. "
            "Existing memories are updated or deleted when the new fact supersedes them."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Self-contained atomic fact"},
                "metadata": {"type": "object", "description": "Optional free-form metadata"},
                "namespace": NAMESPACE_SCHEMA,
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "add_conversation",
        "description": (
            "Distil durable facts from conversation turns (noise such as 'ok' or 'try again' is dropped) "
            "and store them with conflict resolution."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "turns": {
                    "type": "array",
                    "items": {
                        "anyOf": [
                            {"type": "string"},
                            {
                                "type": "object",
                                "properties": {"role": {"type": "string"}, "content": {"type": "string"}},
                                "required": ["content"],
                            },
                        ]
                    },
                },
                "metadata": {"type": "object"},
                "namespace": NAMESPACE_SCHEMA,
            },
            "required": ["turns"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_memory",
        "description": "Selective hybrid (semantic + keyword) memory search with similarity cutoff.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 5},
                "min_similarity": {"type": "number", "minimum": 0, "maximum": 1},
                "namespace": NAMESPACE_SCHEMA,
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_memories",
        "description": "List stored memories newest-first, scoped to a namespace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 100},
                "offset": {"type": "integer", "minimum": 0, "default": 0},
                "namespace": NAMESPACE_SCHEMA,
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "delete_memory",
        "description": "Delete a memory by id inside a namespace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "namespace": NAMESPACE_SCHEMA,
            },
            "required": ["id"],
            "additionalProperties": False,
        },
    },
]


class MCPServer:
    """Model Context Protocol server over stdio (newline-delimited JSON-RPC 2.0).

    Implements ``initialize``, ``ping``, ``tools/list`` and ``tools/call``.
    Nothing except JSON-RPC responses is written to stdout.
    """

    def __init__(self, bot: UnifiedMemoryBot | None = None) -> None:
        self.bot = bot or get_bot()

    # ------------------------------------------------------------- dispatching
    @staticmethod
    def _namespace(arguments: dict[str, Any]) -> str:
        """Read and validate the ``namespace`` tool argument."""
        namespace = arguments.get("namespace") or DEFAULT_NAMESPACE
        return validate_namespace(namespace)

    @staticmethod
    def _integer_argument(arguments: dict[str, Any], name: str, default: int) -> int:
        """Read an integer tool argument exactly, rejecting anything else.

        JSON carries ``5``, ``5.0`` and ``"5"`` as different values; only a
        whole number is accepted so a fractional or textual limit can never be
        silently truncated into a different request.
        """
        raw = arguments.get(name, default)
        if isinstance(raw, bool):
            raise ValueError(f"{name!r} must be an integer")
        if isinstance(raw, int):
            return raw
        if isinstance(raw, str) and raw.strip().isdigit():
            return int(raw.strip())
        raise ValueError(f"{name!r} must be an integer")

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute one MCP tool and return its JSON payload."""
        arguments = arguments or {}
        if name == "add_memory":
            text = arguments.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("'text' is required and must be a non-empty string")
            namespace = self._namespace(arguments)
            outcome = self.bot.add_memory(
                text, arguments.get("metadata") or {}, namespace=namespace
            )
            return outcome.model_dump(mode="json")
        if name == "add_conversation":
            turns = arguments.get("turns")
            if not isinstance(turns, list) or not turns:
                raise ValueError("'turns' is required and must be a non-empty list")
            namespace = self._namespace(arguments)
            outcomes = self.bot.add_conversation(
                turns, arguments.get("metadata") or {}, namespace=namespace
            )
            return {"extracted": len(outcomes), "results": [o.model_dump(mode="json") for o in outcomes]}
        if name == "search_memory":
            query = arguments.get("query")
            if not isinstance(query, str) or not query.strip():
                raise ValueError("'query' is required and must be a non-empty string")
            namespace = self._namespace(arguments)
            limit = self._integer_argument(arguments, "limit", 5)
            min_similarity = arguments.get("min_similarity")
            hits = self.bot.search_memory(
                query, limit=limit, min_similarity=min_similarity, namespace=namespace
            )
            return {"query": query, "namespace": namespace, "count": len(hits), "results": hits}
        if name == "list_memories":
            namespace = self._namespace(arguments)
            records = self.bot.list_memories(
                limit=self._integer_argument(arguments, "limit", 100),
                offset=self._integer_argument(arguments, "offset", 0),
                namespace=namespace,
            )
            return {
                "namespace": namespace,
                "count": len(records),
                "total": self.bot.store.count(namespace),
                "results": records,
            }
        if name == "delete_memory":
            memory_id = arguments.get("id")
            if not isinstance(memory_id, str) or not memory_id:
                raise ValueError("'id' is required")
            namespace = self._namespace(arguments)
            deleted = self.bot.delete_memory(memory_id, namespace=namespace)
            if not deleted:
                raise ValueError(f"memory {memory_id} not found in namespace '{namespace}'")
            return {"deleted": True, "id": memory_id, "namespace": namespace}
        raise KeyError(f"unknown tool: {name}")

    def handle(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Handle one JSON-RPC request; returns None for notifications."""
        request_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params") or {}
        is_notification = "id" not in request

        def ok(result: dict[str, Any]) -> dict[str, Any]:
            return {"jsonrpc": "2.0", "id": request_id, "result": result}

        def fail(code: int, message: str) -> dict[str, Any]:
            return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}

        if not isinstance(method, str) or not method:
            return None if is_notification else fail(-32600, "invalid request")

        if method == "initialize":
            result = ok(
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                }
            )
            return None if is_notification else result

        if method in {"notifications/initialized", "notifications/cancelled"}:
            return None

        if method == "ping":
            return None if is_notification else ok({})

        if method == "tools/list":
            return None if is_notification else ok({"tools": MCP_TOOLS})

        if method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(name, str) or not isinstance(arguments, dict):
                return None if is_notification else fail(-32602, "invalid params: 'name' and 'arguments' required")
            try:
                payload = self.call_tool(name, arguments)
            except KeyError as exc:
                return None if is_notification else fail(-32602, str(exc))
            except ValueError as exc:
                return None if is_notification else fail(-32602, f"{name}: {exc}")
            except Exception as exc:
                logger.exception("MCP tool failed: %s", name)
                error_result = {
                    "content": [{"type": "text", "text": f"tool {name} failed: {exc}"}],
                    "isError": True,
                }
                return None if is_notification else ok(error_result)
            return None if is_notification else ok(
                {"content": [{"type": "text", "text": json.dumps(payload, default=str)}], "isError": False}
            )

        return None if is_notification else fail(-32601, f"method not found: {method}")

    # ------------------------------------------------------------------- stdio
    def serve_stdio(self, stdin=None, stdout=None) -> None:
        """Serve MCP over newline-delimited JSON-RPC until stdin closes.

        stdout carries only JSON-RPC responses. Logging is configured and any
        root handler bound to stdout is moved to stderr first, so a chatty
        client or library cannot corrupt the protocol stream.
        """
        stdin = stdin or sys.stdin
        stdout = stdout or sys.stdout
        configure_logging()
        _redirect_stdout_handlers_to_stderr()
        logger.info("MCP server listening on stdio")
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError:
                stdout.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}) + "\n")
                stdout.flush()
                continue
            if not isinstance(request, dict):
                stdout.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid request"}}) + "\n")
                stdout.flush()
                continue
            response = self.handle(request)
            if response is not None:
                stdout.write(json.dumps(response) + "\n")
                stdout.flush()


# --------------------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: REST server by default, ``--mcp`` for stdio MCP."""
    # Load .env before defaults are read, so PORT/HOST/UMEMB_* from the file apply.
    # Real environment variables always win.
    load_env_file()
    parser = argparse.ArgumentParser(prog=SERVER_NAME, description="Unified vector memory service")
    parser.add_argument("--version", action="version", version=f"%(prog)s {SERVER_VERSION}")
    parser.add_argument("--mcp", action="store_true", help="Serve the MCP protocol on stdio")
    parser.add_argument(
        "--host",
        default=os.environ.get("HOST", "127.0.0.1"),
        help="Bind address (default 127.0.0.1; containers pass 0.0.0.0)",
    )
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--db", default=None, help="SQLite database path (overrides UMEMB_DB_PATH)")
    parser.add_argument(
        "--log-level",
        default=os.environ.get("LOG_LEVEL", "INFO"),
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Log verbosity (default INFO)",
    )
    args = parser.parse_args(argv)

    configure_logging(args.log_level)
    if args.db:
        os.environ["UMEMB_DB_PATH"] = args.db

    global _bot
    _bot = None
    if args.mcp:
        MCPServer(get_bot()).serve_stdio()
        return 0
    uvicorn.run(create_app(get_bot()), host=args.host, port=args.port, log_config=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

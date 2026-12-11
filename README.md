<div align="center">

# unified-memory-bot

**A unified, selective vector memory layer for AI tools — one SQLite WAL file shared across MCP, REST API, CLI, and Web UI.**

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
<kbd>Python 3.11+</kbd>
<kbd>License: MIT</kbd>
<kbd>MCP: stdio + Streamable HTTP</kbd>
<kbd>Storage: SQLite WAL + FTS5</kbd>

[Quickstart](#quickstart) · [Architecture](#architecture) · [Web UI](#web-memory-explorer-ui) · [Comparison](#why-unified-memory-bot) · [MCP](#mcp) · [Benchmarks](#benchmarks) · [Contributing](#contributing)

</div>

- **Extract** — distill raw conversation turns into durable atomic facts and drop conversational filler.
- **Resolve** — compare candidate facts against existing memories via `ADD`, `UPDATE`, `DELETE`, or `SKIP` to prevent stale contradictions.
- **Retrieve selectively** — combine semantic vector similarity and FTS5 keyword search with similarity cutoffs and recency weighting.
- **Stay isolated** — scope every memory to a namespace so separate projects, users, and agents safely share one database.

## Architecture

```mermaid
flowchart LR
    A[Input] --> B[Extractor]
    B --> C["Conflict Resolver<br/>(ADD / UPDATE / DELETE / SKIP)"]
    C --> D["SQLite WAL<br/>(FTS5 + Float32 Vector Cache)"]
    D --> E[Hybrid Retriever]
    E --> F["MCP / REST / Web UI"]
```


## Why unified-memory-bot?

| Capability | unified-memory-bot | Mem0 | Zep / Graphiti | Letta | Basic SQLite MCP |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Deployment** | Single local SQLite WAL file (zero external DB) | Cloud or multi-store setup | Neo4j / Postgres + server | Stateful agent runtime | Local SQLite file |
| **Conflict Resolution** | Built-in `ADD` / `UPDATE` / `DELETE` / `SKIP` | LLM-driven deduplication | Temporal knowledge graph | Agent-managed memory blocks | Append-only (manual cleanup) |
| **Search** | Hybrid FTS5 + Float32 Vector Cache + recency | Vector + optional graph | Graph + hybrid search | Tool-based recall | Keyword or basic vector |
| **Interfaces** | MCP (stdio + Streamable HTTP), REST, CLI, Web UI | SDK / Cloud REST API | SDK / REST / MCP | SDK / REST / ADE | MCP stdio only |
| **Namespace Isolation** | First-class per-project/user/agent namespaces | User / Agent / Run IDs | Group / Session IDs | Per-agent state | Typically single store |
| **Inspection & Lineage** | Built-in Web UI (`/ui`) + CLI (`inspect`, `status`) | Dashboard (cloud) | Graph explorer | ADE UI | Manual SQL queries |

## Web Memory Explorer (/ui)

Start the HTTP server (`umemb` or `umemb serve`) and open the `/ui` route in your browser (default port `8000`) to inspect and test your memory store interactively:

- **Overview Cards**: Live counts of total memories, active namespaces, vector cache size, and database health at a glance.
- **Hybrid Search Playground**: Run queries across namespaces with adjustable top-`k` and minimum similarity thresholds, inspecting combined FTS5 keyword and cosine vector scores.
- **Memory & Lineage Timeline**: Browse stored memories chronologically, inspect metadata and conflict-resolution history (`ADD` / `UPDATE` / `DELETE` / `SKIP`), and delete stale entries.
- **`UMEMB_API_KEY` Support**: When `UMEMB_API_KEY` is set on the server, `/ui` prompts for the bearer key and attaches it to all API requests automatically.

## Quickstart

Two commands, no configuration, no API keys:

```bash
pip install -e .                # add extras: .[test], .[embeddings]
umemb add "User prefers dark mode editors"
umemb search "which editor theme"
```

`umemb` creates `~/.unified-memory-bot/memory.db` on first use. To run the
service instead:

```bash
umemb                           # REST API on http://127.0.0.1:8000 (open it for a landing page)
umemb serve --host 0.0.0.0      # bind all interfaces (Docker does this)
umemb mcp                       # MCP stdio server for Claude Desktop, Cursor, etc.
```

Without the package install, the same code runs as modules:

```bash
python -m src.cli add "User prefers dark mode editors"
python -m src.cli search "which editor theme"
python -m src.server            # REST API
python -m src.server --mcp      # MCP stdio server
```

There is nothing to configure: with no `OPENAI_API_KEY` the extractor runs its
deterministic offline heuristic gate and embeddings use a local feature-hashing
model. Add `OPENAI_API_KEY` to switch the extractor to the LLM path (it falls
back to the heuristic gate if a call fails).

### Command line

```
umemb add TEXT [-n NAMESPACE] [--metadata KEY=VALUE ...] [--json]
umemb search QUERY [-n NAMESPACE] [-k 5] [--min-similarity 0.2] [--json]
umemb list [-n NAMESPACE] [-l 20] [--offset 0] [--json]
umemb get ID | umemb delete ID
umemb export -n NAMESPACE [-o backup.jsonl] [--no-embeddings]
umemb import backup.jsonl [-n NEW_NAMESPACE]     # '-' reads stdin
umemb health [--url http://127.0.0.1:8000]       # local stats or a remote probe
umemb setup [--client claude|cursor|generic]     # ready-to-paste MCP client config
umemb version
umemb status
umemb inspect ID
umemb bench
```

`--json` on `add`, `search` and `list` prints machine-readable output for
scripts. Every command accepts `--db PATH` to point at a specific SQLite file.

With no `OPENAI_API_KEY`, the extractor runs its deterministic offline
heuristic gate and embeddings use a local feature-hashing model, so the whole
pipeline works with zero external services. Add `OPENAI_API_KEY` to switch the
extractor to the LLM path (it falls back to the heuristic gate if a call fails).

For stronger local semantic recall, install the optional backend and select it:

```bash
pip install fastembed
UMEMB_EMBEDDING_PROVIDER=fastembed python -m src.server   # BAAI/bge-small-en-v1.5
```

`src.server` has no import-time side effects: `get_app()` (below) is the lazy
application factory used by uvicorn, and `.env` is read by the CLI entry point.

```bash
uvicorn src.server:get_app --factory --host 127.0.0.1 --port 8000
```

The CLI binds `127.0.0.1` by default so a laptop is not exposed by accident;
pass `--host 0.0.0.0` (the Docker image does) when you need network access.

## Before / after: noise distillation

Conversation turns handed to `add_conversation`:

```
1. I use MySQL for all my side projects.
2. ok, sounds good
3. We migrated to Postgres last weekend.
4. try again
5. I prefer dark mode in all my editors.
```

Facts after extraction (turns 2 and 4 produce nothing):

```
- I use MySQL for all my side projects          (decision, 0.85)
- We migrated to Postgres last weekend          (decision, 0.85)
- I prefer dark mode in all my editors          (preference, 0.80)
```

What lands in memory after conflict resolution - `ADD`, `DELETE`, `ADD`:

```
- We migrated to Postgres last weekend          (the MySQL fact was deleted)
- I prefer dark mode in all my editors
```

Searching later returns only the current state, not both databases and not the
acknowledgements.

## REST API

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/memories` | Add one atomic fact (optionally via the extraction gate) |
| `POST` | `/memories/conversation` | Extract facts from turns and resolve them |
| `GET` | `/memories/search?q=&limit=&min_similarity=` | Hybrid search with cutoff |
| `GET` | `/memories?limit=&offset=` | List memories newest-first |
| `GET` | `/memories/{id}` | Fetch one memory (superseded ids report their lineage) |
| `GET` | `/memories/{id}/lineage` | Memories that `{id}` superseded |
| `GET` | `/memories/export?namespace=` | Stream one namespace as JSONL (active + lineage) |
| `POST` | `/memories/import?namespace=` | Import JSONL from `/memories/export` atomically |
| `DELETE` | `/memories/{id}` | Delete one memory |
| `POST` | `/mcp` | MCP Streamable HTTP transport (JSON-RPC 2.0) |
| `GET` | `/healthz` | Health, extractor mode, FTS5 availability, total count |
| `GET` | `/` | Self-contained landing page (docs, health, MCP snippet) |

Every memory endpoint is scoped by `namespace` (default `"default"`): pass it
as a query parameter on reads and as a JSON field on writes. A fact can only be
read, updated or deleted from the namespace that owns it; a wrong namespace
returns `404`.

Interactive docs live at `/docs` (and `/openapi.json`). `POST /memories`,
`POST /memories/conversation` and `GET /memories/{id}/lineage` carry worked
examples in the schema, so Swagger shows realistic bodies, and a `422` names
the offending field, its location and the rejected input.

When a fact supersedes older ones, the old rows move to the `memory_lineage`
table with `superseded_by` pointing at the replacement, and the replacement
records `supersedes: [ids]` in its metadata. `POST /memories` returns
`superseded_by`, and `GET /memories/{id}/lineage` lists what `{id}` replaced.

Errors use one shape:

```json
{"error": {"code": "validation_error", "message": "request validation failed", "details": {"errors": []}}}
```

Every response carries an `X-Request-Id` header; logs are JSON lines with the
same request id, propagated through a `contextvars.ContextVar` so concurrent
requests never share one.

### Auth and origin guard

Two optional controls keep a shared or tunnelled instance safe:

- **Bearer auth.** Set `UMEMB_API_KEY` and every route except `GET /healthz`
  requires `Authorization: Bearer <key>` (compared with
  `hmac.compare_digest`, so timing does not leak the prefix). Unset, the server
  stays open for local development.
- **Origin allow-list.** A request whose `Origin` header is present must match
  `UMEMB_ALLOWED_ORIGINS` (comma-separated exact origins, default
  `http://localhost:*`, `http://127.0.0.1:*`, `http://[::1]:*` on any port).
  Anything else gets `403 origin_not_allowed`, which blocks DNS-rebinding
  attacks on the `/mcp` endpoint. Clients that send no `Origin` header (curl,
  MCP clients, server-to-server) are unaffected.

### Backup and migration

`GET /memories/export` streams newline-delimited JSON: one `{"type": "memory"}`
record per active fact (with its id, embedding and timestamps) followed by
`{"type": "lineage"}` records for superseded facts, so update history survives
the trip. `POST /memories/import` takes that file, validates every line, and
writes it in one transaction - a malformed line returns `400` with its line
number and imports nothing. Re-importing into a namespace a row already lives in
keeps its id, so replays stay idempotent. `?namespace=` retargets the whole file
for a migration, and a row is never moved out of its original namespace: an id
already used elsewhere in the database is imported under a fresh id, with
`superseded_by` links inside the file remapped to match.

```bash
# back up one namespace
curl -sN 'http://localhost:8000/memories/export?namespace=acme-api' > acme-api.jsonl

# restore into a fresh database, or copy it into another namespace
curl -s -X POST 'http://localhost:8000/memories/import' \
  -H 'Content-Type: application/x-ndjson' --data-binary @acme-api.jsonl
curl -s -X POST 'http://localhost:8000/memories/import?namespace=acme-api-v2' \
  -H 'Content-Type: application/x-ndjson' --data-binary @acme-api.jsonl
```

```bash
# add a fact to a namespace
curl -s -X POST http://localhost:8000/memories \
  -H 'Content-Type: application/json' \
  -d '{"text": "User migrated the billing service to Postgres", "namespace": "acme-api", "metadata": {"source": "chat"}}'

# distil a conversation (noise is dropped automatically)
curl -s -X POST http://localhost:8000/memories/conversation \
  -H 'Content-Type: application/json' \
  -d '{"turns": ["I use MySQL for side projects.", "ok", "We migrated to Postgres last weekend."], "namespace": "acme-api"}'

# selective search
curl -s 'http://localhost:8000/memories/search?q=billing%20Postgres&limit=3&min_similarity=0.2&namespace=acme-api'

# list and delete
curl -s 'http://localhost:8000/memories?limit=10&namespace=acme-api'
curl -s -X DELETE 'http://localhost:8000/memories/<id>?namespace=acme-api'
```

```bash
python -m uvicorn src.server:get_app --factory --reload   # alternative dev runner
```

## MCP server

The MCP tools are served over two transports from one handler: `--mcp` speaks
stdio (newline-delimited JSON-RPC 2.0) with no extra SDK dependency, and a
running REST server exposes the same tools at `POST /mcp` (MCP Streamable
HTTP). Tools: `add_memory`, `add_conversation`, `search_memory`,
`list_memories`, `delete_memory`; each accepts an optional `namespace`
argument (default `"default"`), and both transports hit the same
`UnifiedMemoryBot`, so a fact added over HTTP is visible to a stdio client
immediately.

### stdio

Client configuration:

```json
{
  "mcpServers": {
    "memory": {
      "command": "python",
      "args": ["-m", "src.server", "--mcp"],
      "cwd": "/path/to/unified-memory-bot",
      "env": {"UMEMB_DB_PATH": "/path/to/memory.db"}
    }
  }
}
```

Any MCP-capable agent can then call, for example,
`search_memory({"query": "which database does the user use", "min_similarity": 0.2, "namespace": "acme-api"})`
before answering.

### Streamable HTTP (`POST /mcp`)

Start the REST server and point a remote or networked client at
`http://127.0.0.1:8000/mcp`. One JSON-RPC 2.0 message per `POST`:

- requests (messages with an `id`) return `200 application/json` with a single
  JSON-RPC response;
- notifications (no `id`, e.g. `notifications/initialized`) return
  `202 Accepted` with an empty body.

```bash
# handshake
curl -s -X POST http://127.0.0.1:8000/mcp \
  -H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "curl", "version": "0"}}}'

# notification -> 202 with an empty body
curl -s -o /dev/null -w '%{http_code}\n' -X POST http://127.0.0.1:8000/mcp \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc": "2.0", "method": "notifications/initialized"}'

# call a tool
curl -s -X POST http://127.0.0.1:8000/mcp \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "search_memory", "arguments": {"query": "which database do we use", "namespace": "acme-api"}}}'
```

A minimal Python client:

```python
import httpx

# Add {"Authorization": "Bearer <UMEMB_API_KEY>"} when auth is enabled.
client = httpx.Client(base_url="http://127.0.0.1:8000")

tools = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).json()
print([tool["name"] for tool in tools["result"]["tools"]])

answer = client.post(
    "/mcp",
    json={
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "search_memory", "arguments": {"query": "database", "namespace": "acme-api"}},
    },
).json()
print(answer["result"]["content"][0]["text"])
```

A browser-based MCP client must send an allowed `Origin` (see
[Auth and origin guard](#auth-and-origin-guard)); non-browser clients omit the
header and are unaffected. When `UMEMB_API_KEY` is set, add
`Authorization: Bearer <key>` to every `/mcp` request.

## Python usage

```python
from src import UnifiedMemoryBot

bot = UnifiedMemoryBot(db_path="./memory.db")

bot.add_conversation(
    [
        "I use MySQL for all my side projects.",
        "ok",
        "We migrated to Postgres last weekend.",
    ],
    namespace="acme-api",
)

hits = bot.search_memory("which database do we use", min_similarity=0.2, namespace="acme-api")
print(bot.memory_context("which database do we use", namespace="acme-api"))
```

Lower-level parts are composable: `MemoryStore`, `FactExtractor`,
`ConflictResolver` and `MemoryRetriever` can be constructed independently (the
tests do exactly that). Every store, resolver and retriever method accepts a
`namespace` argument with the same default.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `UMEMB_DB_PATH` | `~/.unified-memory-bot/memory.db` | SQLite file (`:memory:` supported) |
| `UMEMB_EMBEDDING_PROVIDER` | `hashing` | `hashing` (offline), `fastembed` (optional local model) or `openai`-compatible API |
| `UMEMB_EMBEDDING_DIM` | `256` | Embedding size for the hashing embedder (fastembed uses the model's size, 384) |
| `FASTEMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Local model for the `fastembed` backend |
| `EMBEDDING_MODEL` / `EMBEDDING_BASE_URL` / `EMBEDDING_API_KEY` | - | API embedder settings |
| `UMEMB_EXTRACTOR` | `auto` | `auto`, `llm` or `mock` |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `LLM_MODEL` | - / OpenAI / `gpt-4o-mini` | Extraction model |
| `UMEMB_MIN_SIMILARITY` | `0.0` | Default cosine cutoff for search |
| `UMEMB_RECENCY_WEIGHT` | `0.25` | Strength of the recency boost |
| `UMEMB_RECENCY_HALF_LIFE_DAYS` | `14` | Recency decay half-life |
| `UMEMB_API_KEY` | unset | When set, require `Authorization: Bearer <key>` on every route except `GET /healthz` |
| `UMEMB_ALLOWED_ORIGINS` | loopback hosts | Comma-separated allowed `Origin` values (DNS-rebinding guard) |
| `UMEMB_MAX_MCP_BODY_BYTES` | `1048576` | Largest accepted `POST /mcp` body (answered with JSON-RPC 413) |
| `UMEMB_MAX_IMPORT_BODY_BYTES` | `67108864` | Largest accepted `POST /memories/import` backup (413 beyond it) |
| `HOST`, `PORT`, `LOG_LEVEL` | `127.0.0.1`, `8000`, `INFO` | REST server |

Secrets come from the environment (or `.env`), never from source. `.env` is
loaded by the CLI entry point (`python -m src.server`), never at import time.

## Tests

```bash
python -m pytest -q
```

169 tests, no network required: store CRUD and persistence, FTS5 ranking with
sanitized special-character queries (`ERR-404`, `C++`, `user:admin`),
WAL/busy-timeout pragmas and legacy-schema migration, namespace isolation
across add/search/list/delete, cross-namespace delete and supersede protection,
abstention on unseen topics, scoped-fact coexistence (dev/prod, cloud/edge),
`superseded_by` lineage, the extractor's LLM path (mocked HTTP) and offline
gate, partial-batch handling, fallback on timeouts, all four resolver actions,
retrieval cutoffs and recency weighting, request-id logging under concurrent
async tasks, lazy import (no side effects), the optional fastembed backend
(fake module), the REST contract (including error shapes and 422s), the MCP
server (dispatch, a real subprocess handshake, and stdout containing only
JSON-RPC lines), the MCP Streamable HTTP transport (200 for requests, 202 for
notifications, 400 for bad bodies, 403 for foreign origins), bearer auth
(401 without or with a wrong key, 200 with the right one, `/healthz` exempt),
JSONL export/import round-trips that preserve lineage, import rollback on a
malformed line, and a scripted 5-turn contradiction / noise-filtering
evaluation.

## Benchmark

`scripts/benchmark.py` measures retrieval quality and latency with no API keys
and no network: it seeds 1,050 synthetic memories across four namespaces in an
in-memory SQLite database and scores three strategies on the same queries —
vector-only search, a reference RRF fusion of the FTS5 and vector rankings, and
the shipped `MemoryRetriever` from `src/retriever.py` (weighted semantic/keyword blend with
BM25 + keyword-coverage fusion and recency weighting) driven exactly as the REST
API and MCP tools drive it. All three share one abstention gate
(`cosine >= 0.3`) and `limit = 5`.

```bash
python3 scripts/benchmark.py          # add --seed N to change the corpus
```

Output of the run on this machine:

```
Corpus: 1050 memories in 4 namespaces, 200 topics x 5 facts, 50 superseded facts. Embedder: HashingEmbedder(dim=256). Seed: 7. Seeding time: 0.44 s.
Queries: 200 exact-token, 200 paraphrased, 50 knowledge-update, 20 unseen. Thresholds: cosine >= 0.3, RRF k = 60, limit = 5.

| Metric | Vector-only | Reference RRF | Shipped Hybrid (MemoryRetriever) |
| --- | --- | --- | --- |
| Precision@5, exact technical tokens | 996/1000 = 0.996 | 1000/1000 = 1.0 | 1000/1000 = 1.0 |
| Precision@5, paraphrased queries | 704/1000 = 0.704 | 704/1000 = 0.704 | 918/1000 = 0.918 |
| Knowledge-update accuracy | 50/50 = 1.0 | 50/50 = 1.0 | 50/50 = 1.0 |
| Abstention rate (unseen topics) | 20/20 = 1.0 | 20/20 = 1.0 | 20/20 = 1.0 |
| p50 search latency (ms) | 0.22 | 0.52 | 0.59 |
| p95 search latency (ms) | 0.33 | 0.73 | 0.81 |

Latency samples per strategy: 1200 measured queries after a 20-query warm-up.

## Write path (same corpus)

| Metric | Value |
| --- | --- |
| Conflict resolution p50 / p95 (ms) | 0.90 / 1.30 |
| Raw store.add throughput | 5608 facts/s (0.18 ms per fact) |
| Build 100-link supersession chain | 43.89 ms |
| lineage_chain() read of 100 links | 1.01 ms |
| Export 1100 records | 47.39 ms |
| Import 1050 memories + 50 lineage records | 37.01 ms |

## Scale (1,050 vs 10,000 memories)

The same metrics again at ten times the corpus size, on one machine, with the
same embedder and thresholds. Accuracy is unchanged at both sizes; latency and
memory stay flat enough to be useful on a phone-sized database too.

| Metric | 1,050 memories | 10,000 memories |
| --- | --- | --- |
| Single `add()` throughput | 3122 facts/s (0.32 ms per fact) | 2970 facts/s (0.34 ms per fact) |
| Batch add (`import_records`) throughput | 47527 facts/s (0.02 ms per fact) | 53088 facts/s (0.02 ms per fact) |
| Conflict resolution p50 / p95 / p99 (ms) | 0.55 / 0.77 / 1.16 | 0.83 / 0.92 / 1.61 |
| Hybrid search p50 / p95 / p99 (ms), cold | 0.65 / 0.84 / 0.94 | 1.61 / 2.24 / 3.23 |
| Hybrid search p50 / p95 / p99 (ms), warm cache | 0.62 / 0.82 / 0.92 | 1.54 / 2.11 / 4.17 |
| Export / import whole corpus (ms) | 29 / 42 (1150 records) | 309 / 315 (10100 records) |
| Precision@5, exact technical tokens | 750/750 = 1.000 | 750/750 = 1.000 |
| Precision@5, paraphrased queries | 694/750 = 0.925 | 641/750 = 0.855 |
| Knowledge-update accuracy | 50/50 = 1.000 | 50/50 = 1.000 |
| Abstention rate (unseen topics) | 20/20 = 1.000 | 20/20 = 1.000 |
| Peak Python heap (build + search) | 3.3 MiB | 28.6 MiB |

What keeps those numbers flat: writes append to the per-namespace vector index
instead of rebuilding it, a fresh insert skips the FTS5 delete (whose
`memory_id` column is UNINDEXED and therefore scans), conflict candidates come
from the FTS index instead of a namespace scan, query embeddings are memoized,
imports run one batched transaction, and the covering `(namespace, updated_at,
id)` / `(namespace, created_at, id)` indexes serve ordered reads. The
paraphrase number at 10k (0.855) is lower than at 1k only because ten times as
many memories compete for five result slots.

## Scenario accuracy (shipped retriever / resolver)

Four harder cases beyond topic recall, run over the same corpus by
`scripts/benchmark.py`:

| Scenario | Score |
| --- | --- |
| Multi-hop composite recall (two topics per query) | 0.620 |
| Lineage chain A->B->C answers newest only | 1.000 |
| Near-miss distractors ranked below the true fact | 1.000 |
| Retractions leave zero active memories | 1.000 |

Multi-hop is the weakest number and the honest one: a single query naming two
topics retrieves five rows, so at best half of a ten-fact ground truth fits in
the result window. The other three are exact by construction: a supersession
chain exposes only its newest value to retrieval, a memory differing from the
true fact by one region/code identifier is ranked below it, and a retraction
("no longer use X", "cancelled Y") removes or supersedes instead of storing a
stale active fact.

When `fastembed` is installed the benchmark also prints a vector-only vs
shipped-retriever comparison under real sentence embeddings; without it that
section reports itself as skipped rather than inventing numbers.

## Startup (fresh interpreter, median of 3 runs)

| Stage | Value |
| --- | --- |
| `import src.server` (cold) | 484 ms |
| `create_app()` | 33 ms |
| `get_app()` end to end | 9 ms |
| Open an existing 1050-memory DB | 1.37 ms |
| First keyword search after open | 0.15 ms |
```

The startup probe runs `python3 -c "import src.server; create_app(); get_app()"`
in a fresh interpreter three times and takes the median, so the server's own
startup cost is measured without warm module caches. The store-open and
first-search rows open the same 1,050-row database on disk.

What it shows on this corpus: the keyword channel recovers every exact-token
miss vector-only makes (0.996 → 1.000 under the shipped retriever). Knowledge
updates and abstention are perfect for all three strategies. The shipped
retriever also beats both baselines on paraphrases (0.918 vs 0.704), because its
fusion adds a keyword-coverage signal next to BM25.

Before vs. after the speed pass, measured with the same scale probe on the
pre-optimization tree and the current one (retrieval corpus, queries and
evaluation logic untouched, so the accuracy rows are a parity check):

| At 10,000 memories | Before | After | Change |
| --- | --- | --- | --- |
| Single `add()` throughput | 816 facts/s | 3,014 facts/s | 3.7× |
| Batch import throughput | 8,631 facts/s | 53,335 facts/s | 6.2× |
| Conflict resolution p50 | 82.37 ms | 0.94 ms | 88× |
| Conflict resolution p99 | 142.67 ms | 2.22 ms | 64× |
| Hybrid search p50 | 3.16 ms | 1.61 ms | 2.0× |
| Export / import whole corpus | 455 / 10,042 ms | 308 / 348 ms | 1.5× / 29× |
| Peak heap, build + search | 37.4 MiB | 28.6 MiB | −24% |

| At 1,050 memories | Before | After | Change |
| --- | --- | --- | --- |
| Single `add()` throughput | 2,065 facts/s | 3,000 facts/s | 1.5× |
| Batch import throughput | 8,660 facts/s | 46,508 facts/s | 5.4× |
| Conflict resolution p50 / p99 | 1.26 / 18.70 ms | 0.58 / 1.15 ms | 2.2× / 16× |
| Hybrid search p50 | 1.19 ms | 0.61 ms | 1.95× |
| Export / import whole corpus | 36 / 227 ms | 28 / 45 ms | 1.3× / 5× |

Accuracy is identical on every scored metric at both sizes (exact-token P@5
1.000, paraphrase P@5 0.925 / 0.855, knowledge update 1.000, abstention 1.000),
so the speed comes from how the work is done, not from what is returned.

Three changes produce that: the active-namespace vectors live in one
L2-normalized `float32` matrix that is built lazily, extended in place on insert
and scored with a single matmul (with a pure-Python fallback); conflict scanning
reads only `id, text` in one query and compares cached token sets instead of
materializing full records and running per-candidate similarity; and imports
write in bounded transactions instead of one commit per record.
`lineage_chain` builds one reverse index instead of rescanning every lineage row
for each node.

Startup, measured the same way on the pre-upgrade tree and the current one
(fresh interpreter, median of 3; noise between runs is ±20%):

| | Before | After |
| --- | --- | --- |
| `import src.server` (cold) | 586 ms | 530 ms |
| `create_app()` | 43 ms | 29 ms |
| `get_app()` end to end | 8 ms | 6 ms |
| Open an existing 1,050-memory DB | 1.1 ms | 1.0 ms |
| First keyword search after open | 9.4 ms | 7.2 ms |

Startup is dominated by importing FastAPI and Pydantic (~460 ms of the ~530 ms
budget), so the app object is built lazily: `import src.server` has no side
effects, logging is configured once, and `get_app()` is the only path that
reads the environment and constructs the application.

Performance budget for this corpus: p95 search under 3 ms and no quality
regression on the four metrics above. Absolute timings move a few percent
between runs and by machine; `python3 scripts/benchmark.py` prints all numbers
above on any box, so compare ratios rather than absolute milliseconds.

The `hashing` embedder is a lexical model: 0.918 paraphrase recall is its
ceiling on this vocabulary, not the retriever's. Running with
`UMEMB_EMBEDDING_PROVIDER=fastembed` indexes real sentence vectors, which is what
recovers semantic recall on paraphrases that share no vocabulary at all; the
keyword channels still help on identifiers either way. The RRF column is a
reference fusion kept for comparison only — the shipped retriever uses a
weighted blend, not RRF.

## Docker

```bash
docker build -t unified-memory-bot .
docker run -p 8000:8000 -v "$PWD/data:/data" unified-memory-bot
docker run -p 9000:9000 -e PORT=9000 -v "$PWD/data:/data" unified-memory-bot   # custom port
```

The image runs as a non-root user, persists the database in `/data` and ships
a health check against `/healthz`. `CMD` and `HEALTHCHECK` both read `$PORT`
(default `8000`), so the container works on hosts that inject a port.

Because the container binds `0.0.0.0`, set a bearer token whenever the port is
reachable from outside the host:

```bash
docker run -p 8000:8000 -e UMEMB_API_KEY="$(openssl rand -hex 32)" -v "$PWD/data:/data" unified-memory-bot
```

Clients then send `Authorization: Bearer <key>`; `GET /healthz` stays open so
the container health check keeps working. Also set `UMEMB_ALLOWED_ORIGINS` when
a browser client calls the API from a non-loopback origin.

## How decisions are made

Resolver thresholds (`ResolutionConfig`):

| Setting | Default | Meaning |
| --- | --- | --- |
| `top_k` | 4 | Similar memories compared per new fact |
| `dedup_threshold` | 0.90 | Cosine at/above which a fact is a near-duplicate -> `SKIP` |
| `update_threshold` | 0.55 | Cosine at/above which a non-contradicting fact refines a memory -> `UPDATE` |
| `contradiction_similarity` | 0.60 | Similarity needed for a term conflict to count, when no replacement wording is used |
| `skip_jaccard` | 0.75 | Token overlap that marks a fact as already covered |

Contradiction detection uses mutually exclusive term groups (databases,
languages, clouds, frontends, OSes, package managers, themes, ...). Different
members of the same group conflict; a replacement phrase ("migrated from X to
Y", "switched to", "instead of") lets the resolver act even when the wording
is dissimilar. Unrelated services may still use different databases - without a
replacement phrase and without high similarity, both facts are kept.

Candidates are assembled from three signals - vector top-K, FTS5 keyword
top-K, and every memory from a conflicting term group - and scoped facts are
protected: when two facts name different environments (dev/prod/staging) or
different edges of the system (cloud/edge/on-prem/browser/server/worker),
they coexist as separate memories instead of overwriting each other. A genuine
conflict supersedes the old row atomically: the new fact and the lineage entry
are written in one transaction, the old row leaves active retrieval and its
text is retained in `memory_lineage` with `superseded_by` set.

Retrieval score:

```
semantic = max(cosine, 0)
keyword  = 1 / (1 + max(bm25, 0))
score    = (0.7 * semantic + 0.3 * keyword) * (1 + recency_weight * exp(-age_days / half_life_days))
```

Candidates below `min_similarity` or `min_score` are dropped before the context
block is built. Writes are synchronous and single-row; there is no background
queue because every operation is a local SQLite transaction.

Storage and scale: databases open in WAL mode with a 5 s busy timeout, so
concurrent readers do not block writers. Every read and write is filtered by
namespace, indexes lead with `(namespace, updated_at DESC)`, and FTS5 queries
are reduced to quoted alphanumeric tokens before they reach `MATCH` - a query
like `C++` or `user:admin` can never raise a syntax error.

## Project layout

```
src/
  store.py       SQLite + FTS5 + vectors, namespaces, lineage, pluggable embedders
  extractor.py   LLM fact-extraction gate with offline fallback
  resolver.py    ADD / UPDATE / DELETE / SKIP conflict resolution
  retriever.py   selective hybrid retrieval, cutoff, recency weighting
  server.py      UnifiedMemoryBot, FastAPI REST API, MCP stdio + POST /mcp
  cli.py         `umemb` subcommands (add/search/list/get/delete/export/import/health)
tests/
  test_memory_eval.py   unit tests + 5-turn evaluation
scripts/
  benchmark.py   offline vector-only vs shipped hybrid retriever benchmark
.github/workflows/ci.yml
Dockerfile
requirements.txt
.env.example
```

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `umemb: command not found` | The package is not installed; run `pip install -e .` or use `python -m src.cli ...` |
| `error: ... is not valid UTF-8` on import | The backup file is not UTF-8 JSONL; re-export it with `umemb export` |
| `413 payload_too_large` | The body exceeds the cap; raise `UMEMB_MAX_MCP_BODY_BYTES` / `UMEMB_MAX_IMPORT_BODY_BYTES` |
| `401` with `WWW-Authenticate: Bearer` | `UMEMB_API_KEY` is set; send `Authorization: Bearer <key>` (`/healthz` stays open) |
| `403 origin not allowed` | A browser sent an `Origin` outside `UMEMB_ALLOWED_ORIGINS`; add it or use the CLI |
| `fastembed` import error | The optional backend is missing; `pip install fastembed` or keep `UMEMB_EMBEDDING_PROVIDER=hashing` |
| `database is locked` | Another process holds a long write; this build uses WAL + a 5 s busy timeout, so retry or stop the other writer |
| `[Errno 98] Address already in use` | Pass another `--port`, or stop the process using it (`ss -ltnp`) |
| `/docs` is blank in an offline network | Swagger UI assets come from a CDN; use `/openapi.json`, `umemb search` or the REST endpoints directly |
| "No memories above the similarity threshold" | Search is selective by design; lower `--min-similarity` or store the fact first |

## Limitations

- The default `hashing` embedder is lexical (word, bigram and character 3/4-gram
  features with feature hashing at 256 dimensions). It is deterministic and
  dependency-free, good for duplicate and contradiction detection, but it still
  caps paraphrased recall (0.918 P@5 shipped on the benchmark corpus) because
  texts that share no vocabulary score near zero. Use
  `UMEMB_EMBEDDING_PROVIDER=fastembed` (local BAAI/bge-small-en-v1.5, optional
  package) or an embeddings API for semantic recall across unseen wording.
- Vector search keeps a per-namespace, L2-normalized `float32` matrix in memory
  and scores it in one matmul (pure-Python fallback without numpy), so it is a
  full scan of the namespace rather than an approximate index. That is fast for
  the tens of thousands of facts a personal memory layer holds; an ANN index
  (sqlite-vec, pgvector) is the next step at much larger scale.
- The heuristic fallback extractor is rule-based and deliberately conservative;
  the LLM path is what understands nuanced phrasing.
- Single-writer SQLite: WAL plus a busy timeout keeps readers and one writer
  smooth on one machine or container volume, but this is not a multi-node
  service.
- Namespaces are an isolation boundary inside one database file, not an
  authorization system: a valid bearer token can address any namespace. For
  per-user isolation run one database (or instance) per tenant and set
  `UMEMB_API_KEY` on shared instances.

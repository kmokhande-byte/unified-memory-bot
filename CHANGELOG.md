# Changelog

All notable changes to `unified-memory-bot` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Repository community standards: `.github/ISSUE_TEMPLATE/bug_report.yml`, `.github/ISSUE_TEMPLATE/feature_request.yml`, `.github/PULL_REQUEST_TEMPLATE.md`, `CONTRIBUTING.md`, and `CHANGELOG.md`.
- Ongoing Web UI and `umemb` CLI enhancements.

## [1.2.0]

### Added
- `umemb setup` CLI helper for Claude Desktop, Cursor, and generic MCP clients (stdio + Streamable HTTP `/mcp`).
- `.dockerignore` and updated `README.md`.
- Expanded evaluation coverage: multi-hop, `A -> B -> C` lineage chains, adversarial near-miss distractors, and retractions.

### Changed
- **Scale & Speed Optimizations:** Per-namespace `float32` vector matrix cache (single `matmul` with pure-Python fallback), covering SQLite indexes + pragmas, batched `import_records` transactions, FTS-based conflict candidate lookup, 256-entry query-embedding LRU cache, and off-event-loop search in `src/server.py`.
- **Accuracy & Conflict Hardening:** Improved temporal/state updates, negations/retractions, and entity collision guards.

### Performance (1,050 vs. 10,000 Memories, Offline `HashingEmbedder`)
- **Single `add()`:** `2,065/s -> 3,122/s` (1k) | `816/s -> 2,970/s` (10k)
- **Batch `import_records`:** `8,660/s -> 46,508/s` (1k) | `8,631/s -> 53,335/s` (10k)
- **Conflict resolution (p50 / p95 / p99):** `1.26 / 8.74 / 18.70 ms -> 0.58 / 0.81 / 1.15 ms` (1k) | `82.37 / 95.01 / 142.67 ms -> 0.94 / 1.30 / 2.22 ms` (10k, ~87x p50)
- **Hybrid search cold (p50 / p95 / p99):** `1.19 / 1.60 / 1.76 ms -> 0.61 / 0.82 / 0.86 ms` (1k) | `3.16 / 4.17 / 4.74 ms -> 1.61 / 2.02 / 2.36 ms` (10k)
- **Export / Import full corpus:** `36 / 227 ms -> 28 / 45 ms` (1k) | `455 / 10,042 ms -> 308 / 348 ms` (10k, ~29x import)
- **Peak Python heap:** `3.9 -> 3.3 MiB` (1k) | `37.4 -> 28.6 MiB` (10k)
- **Accuracy Parity (1k & 10k):** Exact `1.000`, Knowledge updates `1.000`, Abstention `1.000`, Lineage `1.000`, Distractors `1.000`, Retractions `1.000`, Paraphrases `0.925` (1k) / `0.855` (10k), Multi-hop `0.620`.
- **Verification:** `169 passed` (`pytest -q`), `ruff check .` clean, `compileall` clean.

## [1.1.0]

### Added
- Zero-config `umemb` CLI (`umemb add`, `umemb search`, `umemb list`, `umemb export/import`, `umemb serve`, `umemb mcp`) backed by `~/.unified-memory-bot/memory.db`.

### Changed
- **7x Faster Hybrid Search & Hardened Store:** WAL mode, 5s `busy_timeout`, FTS5 query sanitization, regex-validated namespace isolation, scope-aware conflict resolution, and bidirectional `superseded_by` lineage.
- **Dual MCP Transports:** Zero-SDK MCP stdio (`umemb mcp`) with strict `stderr` logging + Streamable HTTP (`POST /mcp`) with `Origin` validation and optional Bearer-token auth (`UMEMB_API_KEY`).

### Performance (1,050 Memories / 4 Namespaces, Offline `HashingEmbedder`)
- **Search latency p50 / p95:** `8.01 ms -> 1.12 ms` (~7.1x faster) / `12.34 ms -> 1.27 ms` (~9.7x faster)
- **Precision@5 (exact / paraphrased):** `0.999 -> 1.000` / `0.542 -> 0.918`
- **Knowledge-update accuracy / Abstention rate:** `1.000` / `1.000`
- **Offline test suite:** `137 passed -> 153 passed`

## [1.0.0]

### Added
- Initial open-source release of `unified-memory-bot` — a single-file SQLite + FTS5 + vector memory layer for AI agents.
- **Dual MCP Transports:** Zero-SDK MCP stdio (`--mcp`) with strict `stderr` logging + MCP Streamable HTTP (`POST /mcp`) with `Origin` validation.
- **Selective Conflict Resolution & Lineage:** Multi-signal conflict detection (vector + FTS5 + migration phrases + conflict groups) with scope-aware coexistence and bidirectional `superseded_by` lineage (`GET /memories/{id}/lineage`).
- **Production-Safe SQLite:** WAL mode, 5s `busy_timeout`, FTS5 query sanitization (`ERR-404`, `C++`, `user:admin`), and regex-validated multi-namespace isolation.
- **Security & Portability:** Optional Bearer-token auth (`UMEMB_API_KEY`), localhost-by-default CLI (`umemb`), and non-destructive JSONL export/import backup.
- **Zero-Cost Offline CI + Optional Local Semantics:** Deterministic `HashingEmbedder` by default (`137+` passing offline tests) and optional lazy-loaded `FastEmbedEmbedder` (`BAAI/bge-small-en-v1.5`).

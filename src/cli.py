"""Zero-config command line interface for unified-memory-bot.

``umemb`` with no arguments starts the HTTP server, exactly like before. Every
other subcommand works directly against the local SQLite file, so a user can
add, search, inspect and back up memories without starting a server, an API
key, or an embedding service.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any

from . import __version__

__all__ = ["main"]

_PROG = "umemb"
_DEFAULT_NAMESPACE = "default"
_COMMANDS = (
    "serve",
    "mcp",
    "add",
    "search",
    "list",
    "get",
    "delete",
    "export",
    "import",
    "health",
    "version",
    "setup",
    "status",
    "inspect",
    "bench",
)


def _bot(db: str | None):
    """Create the bot lazily so ``umemb --help`` stays instant."""
    if db:
        os.environ["UMEMB_DB_PATH"] = db
    from .server import UnifiedMemoryBot

    return UnifiedMemoryBot()


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False, default=str))


def _use_color() -> bool:
    return not os.environ.get("NO_COLOR") and sys.stdout.isatty()


def _fmt_bytes(num_bytes: int | float) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{int(size)} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def _score_badge(score: float) -> str:
    text = f"{score:.3f}"
    if not _use_color():
        return text
    if score >= 0.75:
        return f"\033[32m{text}\033[0m"
    if score >= 0.45:
        return f"\033[33m{text}\033[0m"
    return f"\033[31m{text}\033[0m"


def _render_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], title: str | None = None) -> str:
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.text import Text

        console = Console(no_color=not _use_color(), force_terminal=_use_color(), width=100)
        table = Table(title=title, show_header=True, header_style="bold")
        for h in headers:
            table.add_column(str(h))
        for row in rows:
            table.add_row(*[Text.from_ansi(str(c)) for c in row])
        with console.capture() as capture:
            console.print(table)
        return capture.get().rstrip("\n")
    except ImportError:
        str_rows = [[str(c) for c in row] for row in rows]
        widths = [len(str(h)) for h in headers]
        for row in str_rows:
            for idx, cell in enumerate(row):
                if idx < len(widths):
                    widths[idx] = max(widths[idx], len(cell))
        sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
        lines: list[str] = []
        if title:
            lines.append(title)
        lines.append(sep)
        lines.append("| " + " | ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers)) + " |")
        lines.append(sep)
        for row in str_rows:
            lines.append("| " + " | ".join((row[i] if i < len(row) else "").ljust(widths[i]) for i in range(len(headers))) + " |")
        lines.append(sep)
        return "\n".join(lines)


def _render_box(title: str, lines: Sequence[str]) -> str:
    try:
        from rich.console import Console
        from rich.panel import Panel

        console = Console(no_color=not _use_color(), force_terminal=_use_color(), width=100)
        panel = Panel("\n".join(lines), title=title, expand=False)
        with console.capture() as capture:
            console.print(panel)
        return capture.get().rstrip("\n")
    except ImportError:
        width = max([len(title) + 2, *(len(line) for line in lines)], default=20)
        top = f"+-- {title} " + "-" * max(0, width - len(title) - 3) + "+"
        bottom = "+" + "-" * (len(top) - 2) + "+"
        body = [f"| {line.ljust(len(top) - 4)} |" for line in lines]
        return "\n".join([top, *body, bottom])

def _parse_metadata(pairs: Sequence[str]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for pair in pairs:
        key, separator, value = pair.partition("=")
        key = key.strip()
        if not separator or not key:
            raise ValueError(f"--metadata expects KEY=VALUE, got {pair!r}")
        try:
            metadata[key] = json.loads(value)
        except json.JSONDecodeError:
            metadata[key] = value
    return metadata


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", default=None, help="SQLite database path (default UMEMB_DB_PATH)")
    parser.add_argument(
        "-n",
        "--namespace",
        default=_DEFAULT_NAMESPACE,
        help="Namespace to read or write (default %(default)s)",
    )


# --------------------------------------------------------------------- commands
def _cmd_add(args: argparse.Namespace) -> int:
    bot = _bot(args.db)
    outcome = bot.add_memory(
        args.text, metadata=_parse_metadata(args.metadata), namespace=args.namespace
    )
    if args.json:
        _print_json(outcome.model_dump(mode="json"))
        return 0
    memory = outcome.memory or {}
    memory_id = memory.get("id", "-")
    print(f"{outcome.action.value} {memory_id} ({outcome.reason})")
    print(memory.get("text", ""))
    if outcome.removed_ids:
        print("removed:", " ".join(outcome.removed_ids))
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    bot = _bot(args.db)
    hits = bot.search_memory(
        args.query,
        limit=args.limit,
        min_similarity=args.min_similarity,
        namespace=args.namespace,
    )
    if args.json:
        _print_json(hits)
        return 0
    if not hits:
        print(f"No memories above the similarity threshold in '{args.namespace}'.")
        return 0
    rows = []
    for hit in hits:
        score = float(hit.get("score", 0.0))
        vec_s = hit.get("vec_score", hit.get("vector_score"))
        fts_s = hit.get("fts_score", hit.get("bm25_score"))
        vec_str = f"{float(vec_s):.2f}" if vec_s is not None else "-"
        fts_str = f"{float(fts_s):.2f}" if fts_s is not None else "-"
        text = str(hit.get("text", "")).replace("\n", " ")
        if len(text) > 72:
            text = text[:69] + "..."
        rows.append([_score_badge(score), f"{vec_str} / {fts_str}", str(hit.get("id", "-")), text])
    print(_render_table(["Score", "Vec / FTS", "ID", "Memory"], rows, title=f"Search: {args.query!r} ({args.namespace})"))
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    bot = _bot(args.db)
    rows = bot.list_memories(limit=args.limit, offset=args.offset, namespace=args.namespace)
    if args.json:
        _print_json(rows)
        return 0
    if not rows:
        print(f"No memories in '{args.namespace}'.")
        return 0
    for row in rows:
        print(f"{row['id']}  {row.get('updated_at', '')}  {row['text']}")
    return 0


def _cmd_get(args: argparse.Namespace) -> int:
    bot = _bot(args.db)
    row = bot.get_memory(args.memory_id, namespace=args.namespace)
    if row is None:
        print(f"error: memory {args.memory_id} not found in '{args.namespace}'", file=sys.stderr)
        return 1
    _print_json(row)
    return 0


def _cmd_delete(args: argparse.Namespace) -> int:
    bot = _bot(args.db)
    if not bot.delete_memory(args.memory_id, namespace=args.namespace):
        print(f"error: memory {args.memory_id} not found in '{args.namespace}'", file=sys.stderr)
        return 1
    print(f"Deleted {args.memory_id} from '{args.namespace}'.")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    bot = _bot(args.db)
    records = bot.export_memories(namespace=args.namespace, include_embeddings=args.embeddings)
    payload = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(payload)
        print(f"Exported {len(records)} records to {args.out}.", file=sys.stderr)
    else:
        sys.stdout.write(payload)
    return 0


def _cmd_import(args: argparse.Namespace) -> int:
    if args.file == "-":
        stream = sys.stdin
        close = False
    else:
        stream = open(args.file, encoding="utf-8")
        close = True
    records: list[dict[str, Any]] = []
    try:
        for line_number, line in enumerate(stream, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: invalid JSON ({exc.msg})") from exc
            if not isinstance(record, dict):
                raise ValueError(f"line {line_number}: expected a JSON object")
            records.append(record)
    finally:
        if close:
            stream.close()
    bot = _bot(args.db)
    counts = bot.import_memories(records, namespace=args.namespace)
    print(
        "Imported {memories} memories and {lineage} lineage records into '{ns}'.".format(
            ns=args.namespace or "their original namespaces", **counts
        )
    )
    return 0


def _cmd_health(args: argparse.Namespace) -> int:
    if args.url:
        url = args.url.rstrip("/") + "/healthz"
        try:
            with urllib.request.urlopen(url, timeout=args.timeout) as response:
                payload = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"error: cannot reach {url}: {exc}", file=sys.stderr)
            return 1
        _print_json(payload)
        return 0
    bot = _bot(args.db)
    store = bot.store
    _print_json(
        {
            "status": "ok",
            "version": __version__,
            "database": store.db_path,
            "memories": store.count(),
            "namespace": args.namespace,
            "namespace_memories": store.count(namespace=args.namespace),
            "embedder": type(store.embedder).__name__,
            "embedding_dim": store.embedder.dim,
        }
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from .server import main as server_main

    forwarded: list[str] = ["--host", args.host, "--port", str(args.port)]
    if args.db:
        forwarded += ["--db", args.db]
    if args.log_level:
        forwarded += ["--log-level", args.log_level]
    if args.mcp:
        forwarded.append("--mcp")
    return server_main(forwarded)


def _cmd_version(_args: argparse.Namespace) -> int:
    print(f"{_PROG} {__version__}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    bot = _bot(args.db)
    stats = bot.store.stats(namespace=args.namespace)
    if args.json:
        _print_json(stats)
        return 0
    lines = [
        f"Version     : {__version__}",
        f"Database    : {stats.get('db_path', '-')} ({_fmt_bytes(stats.get('db_bytes', 0))})",
        f"Namespace   : {stats.get('namespace') or 'all'}",
        f"Memories    : {stats.get('active_memories', 0)} active / {stats.get('total_memories', 0)} total",
        f"Lineage     : {stats.get('lineage_count', 0)} ({stats.get('total_lineage', 0)} total)",
        f"FTS5        : {'enabled' if stats.get('fts5') else 'disabled'}",
        f"Embedder    : {stats.get('embedder', '-')} ({stats.get('embedding_dim', 0)}d)",
    ]
    print(_render_box("Unified Memory Bot Status", lines))
    ns_counts = stats.get("namespace_counts") or {}
    if ns_counts:
        rows = [[ns, count] for ns, count in sorted(ns_counts.items())]
        print(_render_table(["Namespace", "Active Memories"], rows))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    bot = _bot(args.db)
    mem = bot.get_memory(args.memory_id, namespace=args.namespace)
    lineage = bot.memory_lineage(args.memory_id, namespace=args.namespace)
    enriched: list[dict[str, Any]] = []
    for item in lineage:
        if isinstance(item, dict) and item.get("id"):
            entry = bot.lineage_entry(str(item["id"]), namespace=args.namespace)
            enriched.append(entry if isinstance(entry, dict) else item)
        elif isinstance(item, dict):
            enriched.append(item)
    if mem is None and not enriched:
        entry = bot.lineage_entry(args.memory_id, namespace=args.namespace)
        if entry is None:
            print(f"error: memory '{args.memory_id}' not found", file=sys.stderr)
            return 1
        enriched = [entry] if isinstance(entry, dict) else []
    payload = {"memory": mem, "lineage": enriched or lineage}
    if args.json:
        _print_json(payload)
        return 0
    mem_dict = mem if isinstance(mem, dict) else {}
    box_lines = [
        f"ID        : {mem_dict.get('id', args.memory_id)}",
        f"Namespace : {mem_dict.get('namespace', args.namespace or 'default')}",
        f"Text      : {mem_dict.get('text', mem_dict.get('content', '(deleted or lineage-only)'))}",
    ]
    if mem_dict.get("created_at"):
        box_lines.append(f"Created   : {mem_dict['created_at']}")
    chain: list[str] = []
    for item in payload["lineage"]:
        if isinstance(item, dict):
            node = str(item.get("memory_id") or item.get("id") or "?")
            action = item.get("action") or item.get("event") or item.get("operation")
            label = f"{node} ({action})" if action else node
        else:
            label = str(item)
        if not chain or chain[-1] != label:
            chain.append(label)
    if not chain:
        chain = [str(mem_dict.get("id", args.memory_id))]
    box_lines.append(f"Lineage   : {' ──▶ '.join(chain)}")
    print(_render_box(f"Memory Inspect: {args.memory_id}", box_lines))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from .server import UnifiedMemoryBot
    try:
        from .extractor import FactExtractor
    except ImportError:
        from .server import FactExtractor  # type: ignore[attr-defined]

    count = max(1, int(args.count))
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "bench.db")
        bot = UnifiedMemoryBot(db_path=db_path, extractor=FactExtractor(mode="mock"))
        t0 = time.perf_counter()
        for idx in range(count):
            bot.store.add(
                f"User benchmark fact {idx}: prefers profile-{idx % 10} on port {8000 + idx}.",
                namespace="bench",
            )
        add_elapsed = time.perf_counter() - t0
        add_ops = count / max(add_elapsed, 1e-9)

        n_queries = max(10, min(50, count))
        latencies_ms: list[float] = []
        for idx in range(n_queries):
            q_start = time.perf_counter()
            bot.search_memory(f"profile-{idx % 10} port {8000 + idx}", namespace="bench", limit=5)
            latencies_ms.append((time.perf_counter() - q_start) * 1000.0)
        latencies_ms.sort()
        p50 = latencies_ms[len(latencies_ms) // 2]
        p95 = latencies_ms[min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.95))]

    payload = {
        "count": count,
        "add_seconds": round(add_elapsed, 4),
        "add_ops_per_sec": round(add_ops, 2),
        "search_queries": n_queries,
        "search_p50_ms": round(p50, 3),
        "search_p95_ms": round(p95, 3),
    }
    if args.json:
        _print_json(payload)
        return 0
    lines = [
        f"Facts seeded   : {count}",
        f"Add throughput : {payload['add_ops_per_sec']:.2f} ops/sec ({payload['add_seconds']:.3f}s)",
        f"Search queries : {n_queries}",
        f"Search p50     : {payload['search_p50_ms']:.3f} ms",
        f"Search p95     : {payload['search_p95_ms']:.3f} ms",
    ]
    print(_render_box("Benchmark", lines))
    return 0

# --------------------------------------------------------------------- setup
_STDIO_CONFIG = {
    "mcpServers": {
        "unified-memory-bot": {
            "command": "umemb",
            "args": ["mcp"],
            "env": {"UMEMB_DB_PATH": "~/.unified-memory-bot/memory.db"},
        }
    }
}

_HTTP_CONFIG = {
    "mcpServers": {
        "unified-memory-bot": {"url": "http://127.0.0.1:8000/mcp", "transport": "http"}
    }
}


def _cmd_setup(args: argparse.Namespace) -> int:
    """Print ready-to-paste MCP client configuration blocks."""
    base = {
        "claude": _claude_config,
        "cursor": _cursor_config,
        "generic": _generic_config,
    }[args.client]
    base()
    return 0


def _claude_config() -> None:
    print("Claude Desktop - paste into the file below (merge with existing keys):")
    print("  macOS: ~/Library/Application Support/Claude/claude_desktop_config.json")
    print("  Windows: %APPDATA%\\Claude\\claude_desktop_config.json")
    print()
    print(json.dumps(_STDIO_CONFIG, indent=2))
    print()
    print("Prefer HTTP? Start `umemb serve --port 8000` and use the /mcp block from")
    print("`umemb setup --client generic` instead.")


def _cursor_config() -> None:
    print("Cursor - Project: .cursor/mcp.json  |  Global: ~/.cursor/mcp.json")
    print()
    print(json.dumps(_STDIO_CONFIG, indent=2))
    print()
    print("Or, with the server already running (`umemb serve --port 8000`):")
    print()
    print(json.dumps(_HTTP_CONFIG, indent=2))


def _generic_config() -> None:
    print("Any MCP client (stdio): launch `umemb mcp` as a subprocess and speak")
    print("JSON-RPC 2.0 over stdin/stdout. Config shape:")
    print()
    print(json.dumps(_STDIO_CONFIG, indent=2))
    print()
    print("Any MCP client (Streamable HTTP): point the client at the running")
    print("server's /mcp endpoint:")
    print()
    print(json.dumps(_HTTP_CONFIG, indent=2))
    print()
    print("With an API key enabled (UMEMB_API_KEY set on the server), send it as a")
    print("bearer token: 'Authorization: Bearer <UMEMB_API_KEY>'.")


# ------------------------------------------------------------------------ parser
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=_PROG,
        description="Selective vector + keyword memory for AI tools.",
        epilog="Run 'umemb serve' (or just 'umemb') to start the HTTP API.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    serve = sub.add_parser("serve", help="Start the REST API (default)")
    serve.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    serve.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    serve.add_argument("--db", default=None)
    serve.add_argument("--log-level", default=os.environ.get("LOG_LEVEL", "INFO"))
    serve.add_argument("--mcp", action="store_true", help="Serve MCP on stdio instead")
    serve.set_defaults(func=_cmd_serve)

    mcp = sub.add_parser("mcp", help="Serve the MCP protocol on stdio")
    mcp.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    mcp.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    mcp.add_argument("--db", default=None)
    mcp.add_argument("--log-level", default=os.environ.get("LOG_LEVEL", "INFO"))
    mcp.set_defaults(func=_cmd_serve, mcp=True)

    add = sub.add_parser("add", help="Add one fact (conflicts are resolved)")
    add.add_argument("text")
    add.add_argument("--metadata", nargs="*", default=[], metavar="KEY=VALUE")
    add.add_argument("--json", action="store_true", help="Print the full JSON outcome")
    _add_common(add)
    add.set_defaults(func=_cmd_add)

    search = sub.add_parser("search", help="Hybrid semantic + keyword search")
    search.add_argument("query")
    search.add_argument("-k", "--limit", type=int, default=5)
    search.add_argument("--min-similarity", type=float, default=None)
    search.add_argument("--json", action="store_true")
    _add_common(search)
    search.set_defaults(func=_cmd_search)

    listing = sub.add_parser("list", help="List memories newest-first")
    listing.add_argument("-l", "--limit", type=int, default=20)
    listing.add_argument("--offset", type=int, default=0)
    listing.add_argument("--json", action="store_true")
    _add_common(listing)
    listing.set_defaults(func=_cmd_list)

    get = sub.add_parser("get", help="Show one memory as JSON")
    get.add_argument("memory_id")
    _add_common(get)
    get.set_defaults(func=_cmd_get)

    delete = sub.add_parser("delete", help="Delete one memory")
    delete.add_argument("memory_id")
    _add_common(delete)
    delete.set_defaults(func=_cmd_delete)

    export = sub.add_parser("export", help="Export a namespace as JSONL")
    export.add_argument("-o", "--out", default=None, help="Write to a file instead of stdout")
    export.add_argument("--no-embeddings", dest="embeddings", action="store_false")
    export.set_defaults(embeddings=True)
    _add_common(export)
    export.set_defaults(func=_cmd_export)

    importer = sub.add_parser("import", help="Import JSONL from 'umemb export' ('-' for stdin)")
    importer.add_argument("file")
    importer.add_argument(
        "-n",
        "--namespace",
        default=None,
        help="Remap into this namespace (default: keep the exported one)",
    )
    importer.add_argument("--db", default=None)
    importer.set_defaults(func=_cmd_import)

    health = sub.add_parser("health", help="Show local stats, or probe a running server")
    health.add_argument("--url", default=None, help="Probe http://host:port/healthz instead")
    health.add_argument("--timeout", type=float, default=5.0)
    _add_common(health)
    health.set_defaults(func=_cmd_health)

    version = sub.add_parser("version", help="Print the version")
    version.set_defaults(func=_cmd_version)

    setup = sub.add_parser(
        "setup",
        help="Print ready-to-paste MCP config for Claude Desktop, Cursor or any MCP client",
    )
    setup.add_argument(
        "--client",
        choices=("claude", "cursor", "generic"),
        default="generic",
        help="Which client's config block to print (default: generic)",
    )
    setup.set_defaults(func=_cmd_setup)

    status_p = sub.add_parser("status", help="Show formatted memory store statistics")
    status_p.add_argument("--json", action="store_true", help="Output raw JSON")
    _add_common(status_p)
    status_p.set_defaults(func=_cmd_status)

    inspect_p = sub.add_parser("inspect", help="Inspect a memory and its lineage tree")
    inspect_p.add_argument("memory_id")
    inspect_p.add_argument("--json", action="store_true", help="Output raw JSON")
    _add_common(inspect_p)
    inspect_p.set_defaults(func=_cmd_inspect)

    bench_p = sub.add_parser("bench", help="Run a local add + search throughput benchmark")
    bench_p.add_argument("-c", "--count", type=int, default=200, help="Number of facts to seed (default: 200)")
    bench_p.add_argument("--json", action="store_true", help="Output raw JSON")
    bench_p.set_defaults(func=_cmd_bench)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch a command. Bare ``umemb`` (or ``umemb --port N``) starts the server."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        return _cmd_serve(_build_parser().parse_args(["serve"]))
    first = args_list[0]
    legacy_flags = first.startswith("-") and first not in {"-h", "--help", "--version"}
    if legacy_flags:
        # Backwards compatibility with the old ``umemb --host ... --port ...``.
        from .server import main as server_main

        return server_main(args_list)
    parsed = _build_parser().parse_args(args_list)
    try:
        return int(parsed.func(parsed))
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

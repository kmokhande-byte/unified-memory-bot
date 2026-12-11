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
)


def _bot(db: str | None):
    """Create the bot lazily so ``umemb --help`` stays instant."""
    if db:
        os.environ["UMEMB_DB_PATH"] = db
    from .server import UnifiedMemoryBot

    return UnifiedMemoryBot()


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False, default=str))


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
    for hit in hits:
        print(f"{hit['score']:.3f}  {hit['id']}  {hit['text']}")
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

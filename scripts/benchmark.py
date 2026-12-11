#!/usr/bin/env python3
"""Offline retrieval benchmark: vector-only vs the shipped hybrid retriever.

Runs with zero API keys and zero external services: it seeds a throwaway
in-memory SQLite database with 1,000 synthetic memories and compares three
retrieval strategies over the same corpus and queries.

Corpus
    200 topics split across four namespaces, five facts per topic. Every topic
    carries two unique technical tokens (``ERR-####`` and ``NODE-####``) and a
    unique ``<adjective> <noun>`` phrase, so a query can be scored against a
    ground-truth set of exactly five relevant memories.

Query sets
    exact        two literal technical tokens (``ERR-0412 NODE-0412``)
    paraphrase   natural-language question using the topic phrase
    update       50 topics whose database fact was superseded (MySQL -> Postgres);
                 scored on whether the current fact ranks first and the
                 superseded text is gone from active recall
    unseen       20 queries about topics absent from the corpus; scored on
                 returning ``[]`` instead of noise

Strategies
    Vector-only  rank by cosine similarity, keep the top 5 with
                 ``cosine >= ABSTAIN_COSINE``.
    Reference RRF fuse the vector top-25 and the FTS5/BM25 top-25 with
                 reciprocal rank fusion (``k = RRF_K``), keep the top 5 whose
                 cosine clears ``ABSTAIN_COSINE`` or that FTS5 matched exactly.
                 This is a reference fusion only, kept as a comparison point;
                 the shipped retriever does not use RRF.
    Shipped      ``src.retriever.MemoryRetriever`` exactly as the REST API and
                 MCP tools use it: weighted semantic (0.7) / keyword (0.3)
                 blend, recency weighting, top-25 candidates from each channel,
                 and the same ``cosine >= ABSTAIN_COSINE`` abstention gate.

All three strategies share the same abstention gate and limit, so the
comparison isolates the ranking behaviour of each channel combination.

Latency is measured per query with ``time.perf_counter`` after 20 warm-up
queries, so it includes embedding of the query text, and reported to two
decimal places.

Write path
    The same corpus also measures the costs that dominate ingestion:
    ``ConflictResolver.resolve`` against a populated namespace, raw
    ``MemoryStore.add`` throughput, building and reading a 100-link
    supersession chain, and a full export/import round trip. Those numbers
    regress visibly if text scanning, caching or lineage traversal gets slower.

With ``UMEMB_EMBEDDING_PROVIDER=fastembed`` the shipped retriever indexes real
sentence vectors, which is what recovers semantic recall on paraphrases; the
default hashing embedder below is a dependency-free stand-in.

Usage::

    python3 scripts/benchmark.py [--seed N]
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# The repository root has to be importable before the package can be imported,
# so these imports cannot move to the top of the file.
from src.extractor import ExtractedFact  # noqa: E402
from src.resolver import ConflictResolver, ResolutionConfig  # noqa: E402
from src.retriever import MemoryRetriever, RetrieverConfig  # noqa: E402
from src.store import (  # noqa: E402
    DEFAULT_NAMESPACE,
    HashingEmbedder,
    MemoryStore,
)

SEED = 7
EMBEDDER_DIM = 256
NAMESPACES = ("alpha", "beta", "gamma", "delta")
TOPICS = 200
FACTS_PER_TOPIC = 5
UPDATED_TOPICS = 50
CANDIDATE_POOL = 25
RRF_K = 60
ABSTAIN_COSINE = 0.30
LIMIT = 5
LATENCY_ROUNDS = 3

ADJECTIVES = (
    "cobalt", "amber", "granite", "harbor", "ivory", "juniper", "kestrel",
    "lantern", "meadow", "nickel", "obsidian", "pepper", "quartz", "raven",
    "silver", "tundra", "umber", "velvet", "willow", "zephyr",
)
NOUNS = (
    "pipeline", "ledger", "inventory", "gateway", "dashboard",
    "scheduler", "archive", "billing", "telemetry", "catalog",
)
VERBS = ("syncs", "exports", "compacts", "verifies", "replays", "indexes")
DETAILS = (
    "every fifteen minutes", "after each deploy", "on a nightly window",
    "when the queue drains", "during the maintenance window",
)
REGIONS = ("eu-west-2", "us-east-1", "ap-south-1", "us-west-2", "eu-central-1")

UNSEEN_QUERIES = (
    "which module renders the lunar observatory dashboards",
    "how do we rotate credentials for the volcano monitoring service",
    "what is the retention policy for the saxophone archive",
    "who owns the glacier telemetry migration",
    "why does the orchestra scheduler drop packets",
    "document the quasar billing reconciliation process",
    "which team maintains the iceberg catalog export",
    "how is the nebula inventory compacted",
    "where are the aurora gateway certificates stored",
    "what replaced the comet dashboard backend",
    "when does the monsoon archive compaction run",
    "which cluster serves the eclipse ledger queries",
    "how does the lagoon scheduler elect a leader",
    "what code reviews the meteor billing changes",
    "which queue handles the granite^2 telemetry bursts",
    "how do we onboard a penguin catalog partner",
    "what indexes the avalanche archive shards",
    "who rotates the sapphire gateway tokens",
    "why is the canyon dashboard slow on mondays",
    "which job seeds the fjord inventory snapshot",
)


def build_corpus(rng: random.Random) -> tuple[MemoryStore, list[dict[str, Any]]]:
    """Seed the synthetic facts and return the store plus per-topic metadata."""
    store = MemoryStore(":memory:", HashingEmbedder(dim=EMBEDDER_DIM))
    topics: list[dict[str, Any]] = []
    per_namespace, remainder = divmod(TOPICS, len(NAMESPACES))
    if remainder:
        raise ValueError(
            f"TOPICS ({TOPICS}) must split evenly across {len(NAMESPACES)} namespaces"
        )
    namespace_bounds = [
        (start, start + per_namespace) for start in range(0, TOPICS, per_namespace)
    ]

    # adjective-major pairing, so topic 0 is "cobalt pipeline", topic 1
    # "cobalt ledger", ...: one exact (adjective, noun) pair per topic.
    pairings = list(itertools.product(ADJECTIVES, NOUNS))
    if TOPICS > len(pairings):
        raise ValueError(f"TOPICS ({TOPICS}) exceeds {len(pairings)} adjective/noun pairs")

    for index in range(TOPICS):
        adjective, noun = pairings[index]
        code = f"ERR-{index:04d}"
        asset = f"NODE-{index:04d}"
        namespace = next(
            name
            for name, (start, end) in zip(NAMESPACES, namespace_bounds, strict=True)
            if start <= index < end
        )
        topic = {
            "index": index,
            "phrase": f"{adjective} {noun}",
            "code": code,
            "asset": asset,
            "namespace": namespace,
            "texts": [],
            "ids": [],
        }
        for slot in range(FACTS_PER_TOPIC):
            text = (
                f"Run {slot + 1} of the {adjective} {noun} {VERBS[(index + slot) % len(VERBS)]} "
                f"{DETAILS[(index * 3 + slot) % len(DETAILS)]} in {REGIONS[(index + slot) % len(REGIONS)]}; "
                f"{code} on {asset}."
            )
            record = store.add(text, namespace=namespace)
            topic["texts"].append(text)
            topic["ids"].append(record.id)
        topics.append(topic)

    return store, topics


def add_superseded_facts(store: MemoryStore, topics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Supersede a MySQL fact with a Postgres fact for the first N topics."""
    updated: list[dict[str, Any]] = []
    for topic in topics[:UPDATED_TOPICS]:
        phrase = topic["phrase"]
        namespace = topic["namespace"]
        stale = store.add(f"The {phrase} sync job stores its results in MySQL.", namespace=namespace)
        current, superseded = store.replace(
            [stale.id],
            f"The {phrase} sync job stores its results in Postgres.",
            namespace=namespace,
            reason="migrated",
        )
        assert superseded == [stale.id]
        updated.append(
            {
                "phrase": phrase,
                "namespace": namespace,
                "stale_id": stale.id,
                "current_id": current.id,
                "stale_text": store.lineage_entry(stale.id, namespace=namespace)["text"],
            }
        )
    return updated


def vector_only(store: MemoryStore, query: str, namespace: str) -> list[str]:
    embedding = store.embedder.embed([query])[0]
    hits = store.vector_search(query_embedding=embedding, limit=LIMIT, namespace=namespace)
    return [record.id for record, similarity in hits if similarity >= ABSTAIN_COSINE]


def hybrid_rrf(store: MemoryStore, query: str, namespace: str) -> list[str]:
    embedding = store.embedder.embed([query])[0]
    vector_hits = store.vector_search(
        query_embedding=embedding, limit=CANDIDATE_POOL, namespace=namespace
    )
    keyword_hits = store.keyword_search(query, limit=CANDIDATE_POOL, namespace=namespace)
    cosine = {record.id: similarity for record, similarity in vector_hits}
    lexical = {record.id for record, _score in keyword_hits}
    fused: dict[str, float] = {}
    for rank, (record, _similarity) in enumerate(vector_hits, start=1):
        fused[record.id] = fused.get(record.id, 0.0) + 1.0 / (RRF_K + rank)
    for rank, (record, _score) in enumerate(keyword_hits, start=1):
        fused[record.id] = fused.get(record.id, 0.0) + 1.0 / (RRF_K + rank)
    ranked = sorted(fused.items(), key=lambda item: item[1], reverse=True)
    return [
        memory_id
        for memory_id, _score in ranked
        if cosine.get(memory_id, 0.0) >= ABSTAIN_COSINE or memory_id in lexical
    ][:LIMIT]


_RETRIEVERS: dict[int, MemoryRetriever] = {}


def shipped_hybrid(store: MemoryStore, query: str, namespace: str) -> list[str]:
    """Run the shipped :class:`MemoryRetriever` exactly as the API/MCP tools do."""
    retriever = shipped_retriever(store)
    return [hit.record.id for hit in retriever.search(query, namespace=namespace)]


STRATEGIES = (
    ("vector", vector_only),
    ("reference_rrf", hybrid_rrf),
    ("shipped", shipped_hybrid),
)


STARTUP_PROBE = textwrap.dedent(
    """
    import json
    import time

    t0 = time.perf_counter()
    import src.server
    import_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    src.server.create_app()
    app_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    src.server.get_app()
    total_ms = (time.perf_counter() - t0) * 1000.0

    print(json.dumps({"import": import_ms, "app": app_ms, "total": total_ms}))
    """
)


def probe_startup(rounds: int = 3) -> dict[str, float]:
    """Cold-start timings, each measured in a fresh interpreter."""
    samples: dict[str, list[float]] = {"import": [], "app": [], "total": []}
    with tempfile.TemporaryDirectory() as tmpdir:
        env = {**os.environ, "UMEMB_DB_PATH": str(Path(tmpdir) / "startup.db")}
        for _ in range(rounds):
            completed = subprocess.run(
                [sys.executable, "-c", STARTUP_PROBE],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(completed.stdout.strip().splitlines()[-1])
            for key in samples:
                samples[key].append(payload[key])
    return {key: statistics.median(values) for key, values in samples.items()}


# --------------------------------------------------------------------------
# Scale benchmark: the same metrics at 1,050 and 10,000 memories.
# --------------------------------------------------------------------------

SCALE_SIZES = (1_050, 10_000)
SCALE_SCORED_QUERIES = 150
SCALE_RESOLVES = 40
SCALE_BATCH_RECORDS = 500
SCALE_UNSEEN = 20


def _scale_phrase(index: int) -> str:
    """A unique ``<adjective> <noun> <index>`` phrase for topic ``index``."""
    adjective = ADJECTIVES[index % len(ADJECTIVES)]
    noun = NOUNS[(index // len(ADJECTIVES)) % len(NOUNS)]
    return f"{adjective} {noun} {index}"


def build_scale_corpus(size: int) -> tuple[MemoryStore, list[dict[str, Any]], float]:
    """A corpus of exactly ``size`` active memories, five facts per topic.

    Returns the store, the topics (with phrase, tokens and ids) and the seed
    time in seconds.
    """
    if size % FACTS_PER_TOPIC:
        raise ValueError(f"scale size {size} is not a multiple of {FACTS_PER_TOPIC}")
    topic_count = size // FACTS_PER_TOPIC
    store = MemoryStore(":memory:", HashingEmbedder(dim=EMBEDDER_DIM))
    topics: list[dict[str, Any]] = []
    begin = time.perf_counter()
    for index in range(topic_count):
        phrase = _scale_phrase(index)
        namespace = NAMESPACES[index % len(NAMESPACES)]
        code = f"ERR-{index:05d}"
        asset = f"NODE-{index:05d}"
        ids: list[str] = []
        for slot in range(FACTS_PER_TOPIC):
            text = (
                f"Run {slot + 1} of the {phrase} {VERBS[(index + slot) % len(VERBS)]} "
                f"{DETAILS[(index * 3 + slot) % len(DETAILS)]} in "
                f"{REGIONS[(index + slot) % len(REGIONS)]}; {code} on {asset}."
            )
            ids.append(store.add(text, namespace=namespace).id)
        topics.append(
            {
                "index": index,
                "phrase": phrase,
                "code": code,
                "asset": asset,
                "namespace": namespace,
                "ids": ids,
            }
        )
    return store, topics, time.perf_counter() - begin


def peak_memory_mib(size: int) -> float:
    """Peak Python heap used while building and searching a ``size`` corpus."""
    import tracemalloc

    tracemalloc.start()
    store, topics, _seconds = build_scale_corpus(size)
    retriever = shipped_retriever(store)
    for topic in topics[:20]:
        retriever.search(f"{topic['code']} {topic['asset']}", namespace=topic["namespace"])
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    store.close()
    return peak / (1024 * 1024)


def shipped_retriever(store: MemoryStore) -> MemoryRetriever:
    """The shipped retriever with the benchmark's thresholds, per store."""
    retriever = _RETRIEVERS.get(id(store))
    if retriever is None:
        retriever = MemoryRetriever(
            store,
            RetrieverConfig(
                limit=LIMIT,
                candidate_k=CANDIDATE_POOL,
                min_similarity=ABSTAIN_COSINE,
            ),
        )
        _RETRIEVERS[id(store)] = retriever
    return retriever


def _quantile(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    position = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
    return ordered[position]


def scale_run(size: int) -> dict[str, Any]:
    """Every scale metric for one corpus size, timed on the shipped code."""
    metrics: dict[str, Any] = {"size": size}
    store, topics, seed_seconds = build_scale_corpus(size)
    metrics["single_add_facts_per_s"] = size / seed_seconds if seed_seconds else float("inf")
    metrics["single_add_ms"] = seed_seconds / size * 1000.0

    # Knowledge updates: a bounded slice of topics, stale MySQL -> current Postgres.
    updated: list[dict[str, Any]] = []
    for topic in topics[: min(len(topics), 50)]:
        phrase, namespace = topic["phrase"], topic["namespace"]
        stale = store.add(
            f"The {phrase} sync job stores its results in MySQL.", namespace=namespace
        )
        current, superseded = store.replace(
            [stale.id],
            f"The {phrase} sync job stores its results in Postgres.",
            namespace=namespace,
            reason="migrated",
        )
        if superseded != [stale.id]:
            raise AssertionError("replace did not supersede the stale fact")
        updated.append(
            {"phrase": phrase, "namespace": namespace, "stale_id": stale.id,
             "current_id": current.id}
        )

    retriever = shipped_retriever(store)
    scored = topics[:: max(1, len(topics) // SCALE_SCORED_QUERIES)][:SCALE_SCORED_QUERIES]
    exact_queries = [
        (f"{topic['code']} {topic['asset']}", topic["namespace"], set(topic["ids"]))
        for topic in scored
    ]
    paraphrase_queries = [
        (f"what broke the {topic['phrase']} sync last run", topic["namespace"], set(topic["ids"]))
        for topic in scored
    ]
    update_queries = [
        (f"which database does the {item['phrase']} sync job use", item["namespace"], item)
        for item in updated
    ]

    def recall(queries: list[tuple[str, str, set[str]]]) -> tuple[int, int]:
        hits = 0
        for query, namespace, relevant in queries:
            hits += len(relevant.intersection(shipped_hybrid(store, query, namespace)))
        return hits, len(queries) * LIMIT

    for query, namespace, _relevant in exact_queries[:10]:
        retriever.search(query, namespace=namespace)

    exact_hits, exact_total = recall(exact_queries)
    paraphrase_hits, paraphrase_total = recall(paraphrase_queries)
    update_correct = 0
    for query, namespace, item in update_queries:
        hits = shipped_hybrid(store, query, namespace)
        if hits and hits[0] == item["current_id"] and item["stale_id"] not in hits:
            update_correct += 1
    abstentions = sum(
        1 for query in UNSEEN_QUERIES[:SCALE_UNSEEN] if not shipped_hybrid(store, query, DEFAULT_NAMESPACE)
    )
    metrics["accuracy"] = {
        "exact": (exact_hits, exact_total),
        "paraphrase": (paraphrase_hits, paraphrase_total),
        "update": (update_correct, len(update_queries)),
        "abstention": (abstentions, min(len(UNSEEN_QUERIES), SCALE_UNSEEN)),
    }

    # Search latency: exact + paraphrase queries, two interleaved rounds.
    timed = [(query, namespace) for query, namespace, _ in exact_queries]
    timed += [(query, namespace) for query, namespace, _ in paraphrase_queries]
    rounds: list[list[float]] = [[], []]
    for round_index in range(2):
        for query, namespace in timed:
            begin = time.perf_counter()
            shipped_hybrid(store, query, namespace)
            rounds[round_index].append((time.perf_counter() - begin) * 1000.0)
    # Round 1 is cold (first sight of every query), round 2 is warm (same
    # queries again, which the query-embedding cache can serve). Reporting both
    # keeps the cache visible instead of hiding it inside one blended median.
    for label, samples in (("search_ms", rounds[0]), ("search_ms_warm", rounds[1])):
        metrics[label] = (
            _quantile(samples, 0.5), _quantile(samples, 0.95), _quantile(samples, 0.99)
        )
    metrics["search_samples"] = len(rounds[0])

    # Conflict resolution against the populated namespaces.
    resolver = ConflictResolver(store, ResolutionConfig())
    resolve_samples: list[float] = []
    for offset, topic in enumerate(topics[:SCALE_RESOLVES]):
        fact = ExtractedFact(
            text=f"The {topic['phrase']} alert threshold is {60 + offset} percent.",
            category="fact",
        )
        begin = time.perf_counter()
        resolver.resolve(fact, namespace=topic["namespace"])
        resolve_samples.append((time.perf_counter() - begin) * 1000.0)
    metrics["resolve_ms"] = (_quantile(resolve_samples, 0.5), _quantile(resolve_samples, 0.95),
                             _quantile(resolve_samples, 0.99))

    # Export / import round trip over the whole corpus.
    namespaces = sorted({topic["namespace"] for topic in topics})
    begin = time.perf_counter()
    backup = [record for namespace in namespaces for record in store.export_records(namespace)]
    metrics["export_ms"] = (time.perf_counter() - begin) * 1000.0
    metrics["export_records"] = len(backup)

    restored = MemoryStore(":memory:", HashingEmbedder(dim=EMBEDDER_DIM))
    begin = time.perf_counter()
    restored_counts = restored.import_records(backup)
    import_seconds = time.perf_counter() - begin
    metrics["import_ms"] = import_seconds * 1000.0
    metrics["import_counts"] = restored_counts

    # Batch add through the bulk path (no per-record round trips).
    batch_store = MemoryStore(":memory:", HashingEmbedder(dim=EMBEDDER_DIM))
    batch_records = backup[:SCALE_BATCH_RECORDS]
    begin = time.perf_counter()
    batch_store.import_records(batch_records)
    batch_seconds = time.perf_counter() - begin
    metrics["batch_add_facts_per_s"] = (
        len(batch_records) / batch_seconds if batch_seconds else float("inf")
    )
    metrics["batch_add_ms"] = batch_seconds / len(batch_records) * 1000.0
    batch_store.close()
    restored.close()
    store.close()
    return metrics


def scale_report() -> None:
    """Print the speed/accuracy table for every configured corpus size."""
    runs = [scale_run(size) for size in SCALE_SIZES]
    peaks = {size: peak_memory_mib(size) for size in SCALE_SIZES}
    print()
    print("## Scale benchmark (same metrics at both corpus sizes)")
    print()
    header = " | ".join(f"{run['size']:,} memories" for run in runs)
    print(f"| Metric | {header} |")
    print("| --- |" + " --- |" * len(runs))
    rows = (
        ("Single `add()` throughput", lambda run: (
            f"{run['single_add_facts_per_s']:.0f} facts/s "
            f"({run['single_add_ms']:.2f} ms per fact)"
        )),
        ("Batch add (`import_records`) throughput", lambda run: (
            f"{run['batch_add_facts_per_s']:.0f} facts/s "
            f"({run['batch_add_ms']:.2f} ms per fact)"
        )),
        ("Conflict resolution p50 / p95 / p99 (ms)", lambda run: (
            f"{run['resolve_ms'][0]:.2f} / {run['resolve_ms'][1]:.2f} / {run['resolve_ms'][2]:.2f}"
        )),
        ("Hybrid search p50 / p95 / p99 (ms), cold", lambda run: (
            f"{run['search_ms'][0]:.2f} / {run['search_ms'][1]:.2f} / {run['search_ms'][2]:.2f}"
        )),
        ("Hybrid search p50 / p95 / p99 (ms), warm cache", lambda run: (
            f"{run['search_ms_warm'][0]:.2f} / {run['search_ms_warm'][1]:.2f} / "
            f"{run['search_ms_warm'][2]:.2f}"
        )),
        ("Export / import whole corpus (ms)", lambda run: (
            f"{run['export_ms']:.0f} / {run['import_ms']:.0f} "
            f"({run['export_records']} records)"
        )),
        ("Precision@5, exact technical tokens", lambda run: (
            f"{run['accuracy']['exact'][0]}/{run['accuracy']['exact'][1]} = "
            f"{run['accuracy']['exact'][0] / run['accuracy']['exact'][1]:.3f}"
        )),
        ("Precision@5, paraphrased queries", lambda run: (
            f"{run['accuracy']['paraphrase'][0]}/{run['accuracy']['paraphrase'][1]} = "
            f"{run['accuracy']['paraphrase'][0] / run['accuracy']['paraphrase'][1]:.3f}"
        )),
        ("Knowledge-update accuracy", lambda run: (
            f"{run['accuracy']['update'][0]}/{run['accuracy']['update'][1]} = "
            f"{run['accuracy']['update'][0] / run['accuracy']['update'][1]:.3f}"
        )),
        ("Abstention rate (unseen topics)", lambda run: (
            f"{run['accuracy']['abstention'][0]}/{run['accuracy']['abstention'][1]} = "
            f"{run['accuracy']['abstention'][0] / run['accuracy']['abstention'][1]:.3f}"
        )),
        ("Peak Python heap (build + search)", lambda run: f"{peaks[run['size']]:.1f} MiB"),
    )
    for label, render in rows:
        cells = " | ".join(render(run) for run in runs)
        print(f"| {label} | {cells} |")
    print()
    print(
        "Accuracy queries per size: "
        f"{min(SCALE_SCORED_QUERIES, SCALE_SIZES[-1] // FACTS_PER_TOPIC)} scored topics "
        f"(exact and paraphrase) and the first 50 knowledge updates; "
        f"search latency over {runs[0]['search_samples']} samples per size."
    )


def run(seed: int) -> int:
    rng = random.Random(seed)
    started = time.perf_counter()
    store, topics = build_corpus(rng)
    updated = add_superseded_facts(store, topics)
    seed_seconds = time.perf_counter() - started

    exact_queries = [
        (f"{topic['code']} {topic['asset']}", topic["namespace"], set(topic["ids"]))
        for topic in topics
    ]
    paraphrase_queries = [
        (f"what broke the {topic['phrase']} sync last run", topic["namespace"], set(topic["ids"]))
        for topic in topics
    ]
    update_queries = [
        (
            f"which database does the {item['phrase']} sync job use",
            item["namespace"],
            item,
        )
        for item in updated
    ]

    results: dict[str, dict[str, Any]] = {}
    for name, strategy in STRATEGIES:
        # Warm up so the first measured query does not include import costs.
        for query, namespace, _relevant in exact_queries[:20]:
            strategy(store, query, namespace)

        exact_hits = 0
        for query, namespace, relevant in exact_queries:
            exact_hits += len(relevant.intersection(strategy(store, query, namespace)))

        paraphrase_hits = 0
        for query, namespace, relevant in paraphrase_queries:
            paraphrase_hits += len(relevant.intersection(strategy(store, query, namespace)))

        update_correct = 0
        for query, namespace, item in update_queries:
            hits = strategy(store, query, namespace)
            if hits and hits[0] == item["current_id"] and item["stale_id"] not in hits:
                update_correct += 1

        abstentions = 0
        for query in UNSEEN_QUERIES:
            if not strategy(store, query, DEFAULT_NAMESPACE):
                abstentions += 1

        exact_total = len(exact_queries) * LIMIT
        paraphrase_total = len(paraphrase_queries) * LIMIT
        results[name] = {
            "exact": exact_hits / exact_total,
            "exact_counts": f"{exact_hits}/{exact_total}",
            "paraphrase": paraphrase_hits / paraphrase_total,
            "paraphrase_counts": f"{paraphrase_hits}/{paraphrase_total}",
            "update": update_correct / len(update_queries),
            "update_counts": f"{update_correct}/{len(update_queries)}",
            "abstention": abstentions / len(UNSEEN_QUERIES),
            "abstention_counts": f"{abstentions}/{len(UNSEEN_QUERIES)}",
        }

    # Latency: interleave both strategies per query and alternate their order
    # each round, so machine noise and warm caches hit both equally.
    latency: dict[str, list[float]] = {name: [] for name, _strategy in STRATEGIES}
    timed_queries = [(query, namespace) for query, namespace, _ in exact_queries]
    timed_queries += [(query, namespace) for query, namespace, _ in paraphrase_queries]
    for round_index in range(LATENCY_ROUNDS):
        order = STRATEGIES if round_index % 2 == 0 else tuple(reversed(STRATEGIES))
        for query, namespace in timed_queries:
            for name, strategy in order:
                begin = time.perf_counter()
                strategy(store, query, namespace)
                latency[name].append((time.perf_counter() - begin) * 1000.0)
    for name, samples in latency.items():
        results[name]["p50"] = statistics.median(samples)
        results[name]["p95"] = statistics.quantiles(samples, n=100)[94]
        results[name]["samples"] = len(samples)

    total_facts = sum(store.count(namespace=namespace) for namespace in NAMESPACES)
    print("## Retrieval benchmark: vector-only vs shipped hybrid retriever")
    print()
    print(
        f"Corpus: {total_facts} memories in {len(NAMESPACES)} namespaces, "
        f"{TOPICS} topics x {FACTS_PER_TOPIC} facts, {UPDATED_TOPICS} superseded facts. "
        f"Embedder: HashingEmbedder(dim={EMBEDDER_DIM}). Seed: {seed}. "
        f"Seeding time: {seed_seconds:.2f} s."
    )
    print(
        f"Queries: {len(exact_queries)} exact-token, {len(paraphrase_queries)} paraphrased, "
        f"{len(update_queries)} knowledge-update, {len(UNSEEN_QUERIES)} unseen. "
        f"Thresholds: cosine >= {ABSTAIN_COSINE}, RRF k = {RRF_K}, limit = {LIMIT}."
    )
    print()
    print("| Metric | Vector-only | Reference RRF | Shipped Hybrid (MemoryRetriever) |")
    print("| --- | --- | --- | --- |")
    print(
        f"| Precision@5, exact technical tokens | {results['vector']['exact_counts']} "
        f"= {results['vector']['exact']} | {results['reference_rrf']['exact_counts']} "
        f"= {results['reference_rrf']['exact']} | {results['shipped']['exact_counts']} "
        f"= {results['shipped']['exact']} |"
    )
    print(
        f"| Precision@5, paraphrased queries | {results['vector']['paraphrase_counts']} "
        f"= {results['vector']['paraphrase']} | {results['reference_rrf']['paraphrase_counts']} "
        f"= {results['reference_rrf']['paraphrase']} | {results['shipped']['paraphrase_counts']} "
        f"= {results['shipped']['paraphrase']} |"
    )
    print(
        f"| Knowledge-update accuracy | {results['vector']['update_counts']} "
        f"= {results['vector']['update']} | {results['reference_rrf']['update_counts']} "
        f"= {results['reference_rrf']['update']} | {results['shipped']['update_counts']} "
        f"= {results['shipped']['update']} |"
    )
    print(
        f"| Abstention rate (unseen topics) | {results['vector']['abstention_counts']} "
        f"= {results['vector']['abstention']} | {results['reference_rrf']['abstention_counts']} "
        f"= {results['reference_rrf']['abstention']} | {results['shipped']['abstention_counts']} "
        f"= {results['shipped']['abstention']} |"
    )
    print(
        f"| p50 search latency (ms) | {results['vector']['p50']:.2f} "
        f"| {results['reference_rrf']['p50']:.2f} | {results['shipped']['p50']:.2f} |"
    )
    print(
        f"| p95 search latency (ms) | {results['vector']['p95']:.2f} "
        f"| {results['reference_rrf']['p95']:.2f} | {results['shipped']['p95']:.2f} |"
    )
    print()
    print(
        "Latency samples per strategy: "
        f"{results['vector']['samples']} measured queries after a 20-query warm-up."
    )

    # -------------------------------------------------------------- write path
    resolver = ConflictResolver(store, ResolutionConfig())
    resolve_samples: list[float] = []
    for offset, topic in enumerate(topics[:40]):
        fact = ExtractedFact(
            text=f"The {topic['phrase']} alert threshold is {60 + offset} percent.",
            category="fact",
        )
        begin = time.perf_counter()
        resolver.resolve(fact, namespace=topic["namespace"])
        resolve_samples.append((time.perf_counter() - begin) * 1000.0)

    ingest_store = MemoryStore(":memory:", HashingEmbedder(dim=EMBEDDER_DIM))
    ingest_count = 200
    begin = time.perf_counter()
    for index in range(ingest_count):
        ingest_store.add(f"Ingest benchmark fact {index} about ledger {index % 17}.")
    ingest_seconds = time.perf_counter() - begin

    chain_store = MemoryStore(":memory:", HashingEmbedder(dim=EMBEDDER_DIM))
    begin = time.perf_counter()
    head = chain_store.add("Version 0 of the release runbook lives in the wiki.")
    for index in range(1, 101):
        head, _ = chain_store.replace(
            [head.id], f"Version {index} of the release runbook lives in the wiki."
        )
    chain_build_ms = (time.perf_counter() - begin) * 1000.0
    begin = time.perf_counter()
    chain = chain_store.lineage_chain(head.id, limit=1000)
    chain_read_ms = (time.perf_counter() - begin) * 1000.0

    begin = time.perf_counter()
    backup = [record for namespace in NAMESPACES for record in store.export_records(namespace)]
    export_ms = (time.perf_counter() - begin) * 1000.0
    restored_store = MemoryStore(":memory:", HashingEmbedder(dim=EMBEDDER_DIM))
    begin = time.perf_counter()
    restored_counts = restored_store.import_records(backup)
    import_ms = (time.perf_counter() - begin) * 1000.0

    print()
    print("## Write path (same corpus)")
    print()
    print("| Metric | Value |")
    print("| --- | --- |")
    print(
        f"| Conflict resolution p50 / p95 (ms) | "
        f"{statistics.median(resolve_samples):.2f} / "
        f"{statistics.quantiles(resolve_samples, n=100)[94]:.2f} |"
    )
    print(
        f"| Raw store.add throughput | {ingest_count / ingest_seconds:.0f} facts/s "
        f"({ingest_seconds / ingest_count * 1000:.2f} ms per fact) |"
    )
    print(f"| Build 100-link supersession chain | {chain_build_ms:.2f} ms |")
    print(f"| lineage_chain() read of {len(chain)} links | {chain_read_ms:.2f} ms |")
    print(
        f"| Export {len(backup)} records | {export_ms:.2f} ms |"
    )
    print(
        f"| Import {restored_counts['memories']} memories + "
        f"{restored_counts['lineage']} lineage records | {import_ms:.2f} ms |"
    )

    # ------------------------------------------------------------------ scale
    scale_report()

    # ------------------------------------------------------------- scenarios
    scenario_evals(store, topics)
    embedder_comparison(seed)

    # ---------------------------------------------------------------- startup
    startup = probe_startup()
    with tempfile.TemporaryDirectory() as tmpdir:
        open_db = str(Path(tmpdir) / "open.db")
        warm = MemoryStore(open_db, HashingEmbedder(dim=EMBEDDER_DIM))
        warm.import_records(backup)
        warm.close()
        begin = time.perf_counter()
        reopened = MemoryStore(open_db, HashingEmbedder(dim=EMBEDDER_DIM))
        open_ms = (time.perf_counter() - begin) * 1000.0
        begin = time.perf_counter()
        reopened.keyword_search("cobalt pipeline ledger", limit=LIMIT)
        first_search_ms = (time.perf_counter() - begin) * 1000.0
        reopened.close()

    print()
    print("## Startup (fresh interpreter, median of 3 runs)")
    print()
    print("| Stage | Value |")
    print("| --- | --- |")
    print(f"| `import src.server` (cold) | {startup['import']:.0f} ms |")
    print(f"| `create_app()` | {startup['app']:.0f} ms |")
    print(f"| `get_app()` end to end | {startup['total']:.0f} ms |")
    print(f"| Open an existing {len(backup) - len(updated)}-memory DB | {open_ms:.2f} ms |")
    print(f"| First keyword search after open | {first_search_ms:.2f} ms |")
    return 0


# --------------------------------------------------------------------------
# Scenario evals: harder retrieval-accuracy cases beyond topic recall.
# --------------------------------------------------------------------------

DISTRACTOR_TOPICS = 60


def scenario_evals(store: MemoryStore, topics: list[dict[str, Any]]) -> None:
    """Print accuracy for multi-hop, lineage-chain and distractor scenarios."""
    shipped = shipped_hybrid
    resolver = ConflictResolver(store, ResolutionConfig())

    # 1. Multi-hop / composite recall: one query naming two topics; the
    #    ground truth is the union of both topics' five memories.
    multi_hop_total = 0
    multi_hop_hits = 0
    for index in range(0, min(40, len(topics) - 1), 2):
        first, second = topics[index], topics[index + 1]
        if first["namespace"] != second["namespace"]:
            continue
        relevant = set(first["ids"]) | set(second["ids"])
        query = f"what changed for the {first['phrase']} and the {second['phrase']} jobs"
        hits = shipped(store, query, first["namespace"])
        multi_hop_hits += len(relevant.intersection(hits))
        multi_hop_total += LIMIT
    multi_hop = multi_hop_hits / multi_hop_total if multi_hop_total else float("nan")

    # 2. Sequential lineage A -> B -> C: only the newest value may answer.
    chain_correct = 0
    chains = 0
    for topic in topics[:30]:
        phrase, namespace = topic["phrase"], topic["namespace"]
        a = store.add(f"The {phrase} sync job stores its results in MySQL.", namespace=namespace)
        b, _ = store.replace([a.id], f"The {phrase} sync job stores its results in Postgres.", namespace=namespace, reason="migrated")
        c, _ = store.replace([b.id], f"The {phrase} sync job stores its results in DuckDB.", namespace=namespace, reason="migrated")
        hits = shipped(store, f"which database does the {phrase} sync job use", namespace)
        chains += 1
        if hits and hits[0] == c.id and a.id not in hits and b.id not in hits:
            chain_correct += 1
    lineage = chain_correct / chains if chains else float("nan")

    # 3. Adversarial near-miss distractors: a memory that shares every word
    #    with the target except one detail (region/code). Recall must rank
    #    the true fact first.
    distractor_top1 = 0
    for topic in topics[:DISTRACTOR_TOPICS]:
        phrase, namespace = topic["phrase"], topic["namespace"]
        true_text = f"The {phrase} sync job failed in {REGIONS[0]} with {topic['code']}."
        near_miss = f"The {phrase} sync job failed in {REGIONS[1]} with {topic['code']}."
        decoy = f"The {phrase} sync job failed in {REGIONS[2]} with {topic['asset']}."
        record = store.add(true_text, namespace=namespace)
        store.add(near_miss, namespace=namespace)
        store.add(decoy, namespace=namespace)
        hits = shipped(store, f"where did the {phrase} sync job fail in {REGIONS[0]}", namespace)
        if hits and hits[0] == record.id:
            distractor_top1 += 1
    distractor = distractor_top1 / DISTRACTOR_TOPICS

    # 4. Retractions: "no longer true" must leave zero active memories.
    retraction_clean = 0
    for topic in topics[60:90]:
        phrase, namespace = topic["phrase"], topic["namespace"]
        resolver.apply(ExtractedFact(text=f"The {phrase} sync job uses MySQL.", category="fact"), namespace=namespace)
        resolution, _record = resolver.apply(
            ExtractedFact(text=f"I no longer use MySQL for the {phrase} sync job.", category="fact"),
            namespace=namespace,
        )
        active = [
            text
            for _mid, text in store.iter_memory_texts(namespace=namespace)
            if "no longer" in text or "uses MySQL" in text
        ]
        if resolution.action.value == "DELETE" and not active:
            retraction_clean += 1
    retraction = retraction_clean / 30
    print()
    print("## Scenario accuracy (shipped retriever / resolver)")
    print()
    print("| Scenario | Score |")
    print("| --- | --- |")
    print(f"| Multi-hop composite recall (two topics per query) | {multi_hop:.3f} |")
    print(f"| Lineage chain A->B->C answers newest only | {lineage:.3f} |")
    print(f"| Near-miss distractors ranked below the true fact | {distractor:.3f} |")
    print(f"| Retractions leave zero active memories | {retraction:.3f} |")


FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"


def embedder_comparison(seed: int) -> None:
    """Compare HashingEmbedder vs fastembed on paraphrase recall (optional)."""
    try:
        from src.store import FastEmbedEmbedder

        fast = FastEmbedEmbedder(FASTEMBED_MODEL)
        fast.embed(["warm up"])  # force the model load before timing anything
    except Exception:
        print()
        print("## Embedder comparison: skipped (fastembed not installed)")
        print()
        print("Install with `pip install fastembed` to compare BAAI/bge-small-en-v1.5.")
        return

    queries = (
        ("how do I rotate the api credentials", "rotate the api credentials"),
        ("what runs after each deploy", "deploy schedule"),
        ("who owns the billing dashboard", "billing dashboard owner"),
        ("why is the search index slow", "slow search index"),
        ("where are gateway certificates kept", "gateway certificate storage"),
        ("how to onboard a new partner", "partner onboarding"),
        ("what handles telemetry bursts", "telemetry burst handling"),
        ("which job seeds the snapshot", "snapshot seeding job"),
    )

    def recall(store: MemoryStore) -> float:
        # Each policy text answers exactly one question; a query hits when
        # the matching policy ranks first under this embedder.
        texts = [f"Policy: the team documents how to {text}." for text, _q in queries]
        for text in texts:
            store.add(text)
        hits = 0
        for index, (_text, question) in enumerate(queries):
            embedding = store.embedder.embed([question])[0]
            results = store.vector_search(
                query_embedding=embedding, limit=1, namespace=DEFAULT_NAMESPACE
            )
            if results and results[0][0].text == texts[index]:
                hits += 1
        return hits / len(queries)

    hashing = MemoryStore(":memory:", HashingEmbedder(dim=256))
    print()
    print("## Embedder comparison (paraphrase hit rate, 8 queries)")
    print()
    print(f"| HashingEmbedder(dim=256) | {recall(hashing):.2f} |")
    print(f"| fastembed {FASTEMBED_MODEL} | {recall(fast):.2f} |")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=SEED, help="Corpus seed (default 7)")
    args = parser.parse_args(argv)
    return run(args.seed)


if __name__ == "__main__":
    raise SystemExit(main())

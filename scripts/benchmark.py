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

With ``UMEMB_EMBEDDING_PROVIDER=fastembed`` the shipped retriever indexes real
sentence vectors, which is what recovers semantic recall on paraphrases; the
default hashing embedder below is a dependency-free stand-in.

Usage::

    python3 scripts/benchmark.py [--seed N]
"""

from __future__ import annotations

import argparse
import itertools
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# The repository root has to be importable before the package can be imported,
# so these imports cannot move to the top of the file.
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
    return [hit.record.id for hit in retriever.search(query, namespace=namespace)]


STRATEGIES = (
    ("vector", vector_only),
    ("reference_rrf", hybrid_rrf),
    ("shipped", shipped_hybrid),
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
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=SEED, help="Corpus seed (default 7)")
    args = parser.parse_args(argv)
    return run(args.seed)


if __name__ == "__main__":
    raise SystemExit(main())

"""Pytest suite: unit tests plus a 5-turn contradiction / noise-filtering eval.

Covers:

* storage CRUD, persistence and the two search primitives (FTS5 + vectors),
* the LLM extraction gate (mocked HTTP) and its offline heuristic fallback,
* all four resolver actions (ADD / UPDATE / DELETE / SKIP),
* selective hybrid retrieval (cutoff + recency weighting),
* the FastAPI REST API (happy path, validation errors, 404 shape),
* the MCP stdio server (direct dispatch and a real subprocess handshake),
* a scripted 5-turn evaluation of contradiction handling and noise filtering.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src import __version__, cli
from src.extractor import ExtractedFact, FactExtractor, HeuristicExtractor, LLMExtractor
from src.resolver import (
    Action,
    ConflictResolver,
    Resolution,
    ResolutionConfig,
    find_conflict_group,
    scopes_differ,
)
from src.retriever import MemoryRetriever, RetrieverConfig
from src.server import (
    MCPServer,
    RequestIdFilter,
    UnifiedMemoryBot,
    _body_limit,
    _request_id_var,
    create_app,
)
from src.store import (
    DEFAULT_NAMESPACE,
    FastEmbedEmbedder,
    HashingEmbedder,
    MemoryStore,
    cosine_similarity,
    get_embedder_from_env,
    sanitize_fts_query,
    validate_namespace,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EMBEDDER_DIM = 256


# --------------------------------------------------------------------- helpers
@pytest.fixture()
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dim=EMBEDDER_DIM)


@pytest.fixture()
def store(embedder: HashingEmbedder) -> MemoryStore:
    return MemoryStore(db_path=":memory:", embedder=embedder)


@pytest.fixture()
def resolver(store: MemoryStore) -> ConflictResolver:
    return ConflictResolver(store, ResolutionConfig())


@pytest.fixture()
def bot(embedder: HashingEmbedder) -> UnifiedMemoryBot:
    """Bot with an in-memory store and the deterministic mock extractor."""
    return UnifiedMemoryBot(
        store=MemoryStore(db_path=":memory:", embedder=embedder),
        embedder=embedder,
        extractor=FactExtractor(mode="mock"),
    )


def make_llm_response(facts: list[dict[str, Any]]) -> dict[str, Any]:
    """Build an OpenAI-compatible chat completion payload."""
    return {"choices": [{"message": {"content": json.dumps({"facts": facts})}}]}


# ----------------------------------------------------------------------- store
class TestMemoryStore:
    def test_add_get_and_metadata_roundtrip(self, store: MemoryStore) -> None:
        record = store.add("User prefers dark mode editors", {"source": "test", "confidence": 0.9})
        fetched = store.get(record.id)
        assert fetched is not None
        assert fetched.text == "User prefers dark mode editors"
        assert fetched.metadata == {"source": "test", "confidence": 0.9}
        assert fetched.created_at and fetched.updated_at
        assert fetched.embedding is not None and len(fetched.embedding) == EMBEDDER_DIM
        assert cosine_similarity(fetched.embedding, fetched.embedding) == pytest.approx(1.0, abs=1e-6)

    def test_add_rejects_blank_text(self, store: MemoryStore) -> None:
        with pytest.raises(ValueError):
            store.add("   ")

    def test_update_changes_text_and_timestamps(self, store: MemoryStore) -> None:
        record = store.add("User uses MySQL for the API")
        updated = store.update(record.id, text="User uses Postgres for the API", metadata={"tier": "db"})
        assert updated is not None
        assert updated.text == "User uses Postgres for the API"
        assert updated.metadata == {"tier": "db"}
        assert updated.created_at == record.created_at
        assert updated.updated_at >= record.updated_at
        assert store.get("missing") is None
        assert store.update("missing", text="nope") is None

    def test_delete_removes_row_and_index(self, store: MemoryStore) -> None:
        record = store.add("The deployment runs on Fly.io every night")
        assert store.delete(record.id) is True
        assert store.delete(record.id) is False
        assert store.get(record.id) is None
        assert store.count() == 0
        assert store.keyword_search("Fly.io") == []

    def test_list_is_newest_first_and_paginated(self, store: MemoryStore) -> None:
        for index in range(3):
            store.add(f"Project alpha milestone {index} is complete")
        records = store.list_memories(limit=2, offset=0)
        assert len(records) == 2
        assert store.count() == 3
        assert len(store.list_memories(limit=10, offset=2)) == 1
        assert records[0].updated_at >= records[1].updated_at

    def test_persists_across_reopen(self, tmp_path: Path, embedder: HashingEmbedder) -> None:
        db_path = str(tmp_path / "memory.db")
        first = MemoryStore(db_path=db_path, embedder=embedder)
        record = first.add("User's team migrated to Postgres", {"team": "backend"})
        first.close()

        second = MemoryStore(db_path=db_path, embedder=embedder)
        try:
            reopened = second.get(record.id)
            assert reopened is not None
            assert reopened.text == "User's team migrated to Postgres"
            hits = second.vector_search(query_text="migrated to Postgres", limit=1)
            assert hits and hits[0][0].id == record.id
        finally:
            second.close()

    def test_keyword_search_ranks_with_bm25(self, store: MemoryStore) -> None:
        assert store.fts_enabled, "SQLite must be built with FTS5 for this test"
        mysql = store.add("User uses MySQL for side projects")
        store.add("User prefers dark mode editors")
        store.add("The office coffee machine is broken")
        hits = store.keyword_search("MySQL", limit=3)
        assert hits, "FTS5 should match the MySQL memory"
        assert hits[0][0].id == mysql.id
        assert 0.0 < hits[0][1] <= 1.0
        assert store.keyword_search("") == []
        assert store.keyword_search("zzz-nonexistent") == []

    def test_vector_search_orders_by_cosine(self, store: MemoryStore) -> None:
        postgres = store.add("User migrated the billing service to Postgres")
        store.add("User likes jazz records")
        hits = store.vector_search(query_text="billing service migrated to Postgres", limit=2)
        assert hits[0][0].id == postgres.id
        assert hits[0][1] > hits[1][1]
        assert all(-1.0 <= score <= 1.0 for _, score in hits)


# ------------------------------------------------------------------- extractor
NOISE_TURNS = [
    "ok",
    "try again",
    "makes sense",
    "sounds good",
    "thanks!",
    "hmm interesting",
    "what do you think?",
    "continue",
]


class TestExtractor:
    @pytest.mark.parametrize("turn", NOISE_TURNS)
    def test_heuristic_filters_noise(self, turn: str) -> None:
        assert HeuristicExtractor().extract([turn]) == []

    def test_heuristic_extracts_and_classifies_facts(self) -> None:
        facts = HeuristicExtractor().extract(
            [
                "I prefer dark mode in all my editors.",
                "We migrated the API from MySQL to Postgres last week.",
                "The acme-api project is deployed on Fly.io.",
            ]
        )
        assert [fact.category for fact in facts] == ["preference", "decision", "project_state"]
        assert facts[0].text == "I prefer dark mode in all my editors"
        assert all(0.0 <= fact.confidence <= 1.0 for fact in facts)

    def test_mock_mode_never_calls_llm(self) -> None:
        calls: list[str] = []

        def http_post(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            calls.append("called")
            return make_llm_response([])

        extractor = FactExtractor(
            mode="mock",
            llm=LLMExtractor(api_key="test-key", http_post=http_post),
        )
        result = extractor.extract(["I prefer tabs over spaces."])
        assert calls == []
        assert result.mode == "mock"
        assert [fact.text for fact in result.facts] == ["I prefer tabs over spaces"]

    def test_llm_mode_parses_strict_json(self) -> None:
        captured: dict[str, Any] = {}

        def http_post(url: str, headers: dict[str, str], body: bytes, timeout: float) -> dict[str, Any]:
            captured["url"] = url
            captured["payload"] = json.loads(body.decode("utf-8"))
            return make_llm_response(
                [
                    {"text": "User uses Postgres for billing", "category": "decision", "confidence": 0.92},
                    {"text": "ok", "category": "fact", "confidence": 0.1},
                ]
            )

        extractor = FactExtractor(
            mode="llm", llm=LLMExtractor(api_key="test-key", http_post=http_post)
        )
        result = extractor.extract(["We migrated billing to Postgres.", "ok"])
        assert result.mode == "llm"
        assert [fact.text for fact in result.facts] == ["User uses Postgres for billing"]
        assert result.facts[0].confidence == pytest.approx(0.92)
        assert captured["url"].endswith("/chat/completions")
        assert captured["payload"]["response_format"] == {"type": "json_object"}
        assert "Conversation turns" in captured["payload"]["messages"][1]["content"]

    def test_llm_rejects_invalid_json_contract(self) -> None:
        def http_post(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {"choices": [{"message": {"content": "not json at all"}}]}

        extractor = LLMExtractor(api_key="test-key", http_post=http_post)
        with pytest.raises(RuntimeError, match="invalid JSON contract"):
            extractor.extract(["I prefer dark mode."])

    def test_llm_failure_falls_back_to_heuristics(self) -> None:
        def http_post(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("connection reset")

        extractor = FactExtractor(
            mode="llm", llm=LLMExtractor(api_key="test-key", http_post=http_post)
        )
        result = extractor.extract(["I prefer dark mode in all my editors."])
        assert result.fallback_used is True
        assert result.mode == "mock"
        assert result.error == "connection reset"
        assert [fact.text for fact in result.facts] == ["I prefer dark mode in all my editors"]

    def test_llm_mode_without_key_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        extractor = FactExtractor(mode="llm", llm=LLMExtractor(api_key=""))
        with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
            extractor.extract(["I prefer dark mode."])

    def test_auto_mode_uses_mock_without_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        assert FactExtractor(mode="auto", llm=LLMExtractor(api_key="")).resolved_mode == "mock"


# --------------------------------------------------------------------- resolver
class TestResolver:
    def test_add_new_fact(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        resolution, record = resolver.apply(ExtractedFact(text="User prefers dark mode editors"))
        assert resolution.action is Action.ADD
        assert record is not None and resolution.result_id == record.id
        assert store.count() == 1

    def test_skip_exact_duplicate(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        resolver.apply(ExtractedFact(text="User prefers dark mode editors"))
        resolution, record = resolver.apply(ExtractedFact(text="User prefers dark mode editors."))
        assert resolution.action is Action.SKIP
        assert store.count() == 1
        assert record is not None and record.text == "User prefers dark mode editors"

    def test_skip_semantic_duplicate(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        resolver.apply(ExtractedFact(text="I prefer dark mode in all my editors"))
        resolution, _ = resolver.apply(
            ExtractedFact(text="I prefer dark mode in all my editors and terminals")
        )
        assert resolution.action is Action.SKIP
        assert store.count() == 1

    def test_update_refines_existing_memory(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        original, _ = resolver.apply(ExtractedFact(text="Our staging server runs on AWS."))
        resolution, record = resolver.apply(
            ExtractedFact(text="Our staging server runs on AWS in the EU region.")
        )
        assert resolution.action is Action.UPDATE
        assert resolution.memory_id == original.result_id
        assert store.count() == 1
        assert record is not None and record.text == "Our staging server runs on AWS in the EU region."

    def test_delete_contradicted_memory(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        old, _ = resolver.apply(ExtractedFact(text="I use MySQL for all my side projects."))
        resolution, record = resolver.apply(
            ExtractedFact(text="We migrated to Postgres last weekend.")
        )
        assert resolution.action is Action.DELETE
        assert old.result_id in resolution.removed_ids
        assert store.get(old.result_id) is None
        assert record is not None and "Postgres" in record.text
        assert store.count() == 1

    def test_migration_with_source_and_target_terms(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        old, _ = resolver.apply(ExtractedFact(text="We use MySQL for the billing service."))
        resolution, record = resolver.apply(
            ExtractedFact(text="We migrated from MySQL to Postgres last weekend.")
        )
        assert resolution.action is Action.DELETE
        assert old.result_id in resolution.removed_ids
        assert record is not None and "Postgres" in record.text
        assert store.count() == 1

    def test_conflicting_unchanged_facts_are_not_dropped(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        """Different services can use different databases; no replacement was stated."""
        resolver.apply(ExtractedFact(text="We use MySQL for billing."))
        resolution, _ = resolver.apply(ExtractedFact(text="We use Postgres for analytics."))
        assert resolution.action is Action.ADD
        texts = [record.text for record in store.list_memories()]
        assert any("MySQL" in text for text in texts)
        assert any("Postgres" in text for text in texts)

    def test_negation_retracts_stale_fact(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        """Regression: "I no longer use X" used to be ADDed, leaving the stale
        fact and its negation both active."""
        old, _ = resolver.apply(ExtractedFact(text="I use MongoDB for the analytics service."))
        resolution, record = resolver.apply(ExtractedFact(text="I no longer use MongoDB."))
        assert resolution.action is Action.DELETE
        assert old.result_id in resolution.removed_ids
        assert store.get(old.result_id) is None
        assert record is None or "no longer" not in record.text
        assert store.count() == 0

    def test_cancellation_retracts_scheduled_fact(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        old, _ = resolver.apply(ExtractedFact(text="Deploy the release at noon on Friday."))
        resolution, _ = resolver.apply(ExtractedFact(text="Cancel the deploy on Friday."))
        assert resolution.action is Action.DELETE
        assert old.result_id in resolution.removed_ids
        assert store.count() == 0

    def test_update_preserves_unrelated_attribute(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        """Regression: updating where Alice lives used to wipe her tea preference."""
        resolver.apply(ExtractedFact(text="Alice likes tea."))
        resolution, _ = resolver.apply(ExtractedFact(text="Alice lives in Paris now."))
        assert resolution.action in (Action.ADD, Action.UPDATE)
        assert store.count() == 2
        texts = [text for _, text in store.iter_memory_texts(namespace="default")]
        assert any("Paris" in text for text in texts)
        assert any("tea" in text for text in texts)

    def test_distinct_people_do_not_overwrite_each_other(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        """Regression: "Bob prefers Vim" used to UPDATE (overwrite) Alice's fact."""
        first, _ = resolver.apply(ExtractedFact(text="Alice prefers Vim for editing."))
        resolution, _ = resolver.apply(ExtractedFact(text="Bob prefers Vim for editing."))
        assert resolution.action is Action.ADD
        assert store.get(first.result_id) is not None
        assert store.count() == 2

    def test_identifier_versions_stay_separate(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        """Regression: v2.3 vs v2.4 used to be merged as near-duplicates."""
        first, _ = resolver.apply(ExtractedFact(text="Deploy version is v2.3 for the billing service."))
        resolution, _ = resolver.apply(ExtractedFact(text="Deploy version is v2.4 for the billing service."))
        assert resolution.action is Action.ADD
        assert store.get(first.result_id) is not None
        assert store.count() == 2

    def test_identifier_tickets_stay_separate(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        first, _ = resolver.apply(ExtractedFact(text="Search ticket ERR-0412 is about login failures."))
        resolution, _ = resolver.apply(ExtractedFact(text="Search ticket ERR-0413 is about login failures."))
        assert resolution.action is Action.ADD
        assert store.get(first.result_id) is not None

    def test_user_ids_stay_separate(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        first, _ = resolver.apply(ExtractedFact(text="user_id_42 requested a refund."))
        resolution, _ = resolver.apply(ExtractedFact(text="user_id_43 requested a refund."))
        assert resolution.action is Action.ADD
        assert store.get(first.result_id) is not None

    def test_acronyms_do_not_split_entities(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        """AWS/API are ordinary words, not identifiers: a refinement still updates."""
        original, _ = resolver.apply(ExtractedFact(text="Our staging server runs on AWS in the US."))
        resolution, record = resolver.apply(ExtractedFact(text="Our staging server runs on AWS in the EU region."))
        assert resolution.action is Action.UPDATE
        assert resolution.memory_id == original.result_id
        assert record is not None and "EU" in record.text

    def test_paraphrase_still_merges(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        """True paraphrases of the same fact must still be deduplicated."""
        first, _ = resolver.apply(ExtractedFact(text="I like Python for scripting."))
        resolution, _ = resolver.apply(ExtractedFact(text="I love Python for scripting."))
        assert resolution.action is Action.UPDATE
        assert resolution.memory_id == first.result_id
        assert store.count() == 1

    def test_sequential_lineage_chain_a_b_c(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        """A -> B -> C updates leave one active memory with a lineage chain."""
        a, _ = resolver.apply(ExtractedFact(text="My favorite database is MySQL."))
        b_res, _ = resolver.apply(ExtractedFact(text="I switched my favorite database to Postgres."))
        assert b_res.action is Action.DELETE and a.result_id in b_res.removed_ids
        c_res, record = resolver.apply(ExtractedFact(text="I switched my favorite database to DuckDB."))
        assert c_res.action is Action.DELETE
        assert store.count() == 1
        assert record is not None and "DuckDB" in record.text
        lineage = store.lineage(record.id)
        assert lineage  # the B -> C link is recorded even for a pure delete

    def test_conflict_group_detection(self) -> None:
        assert find_conflict_group("I use MySQL", "We migrated to Postgres") == "database"
        assert find_conflict_group("I use MySQL", "MySQL is the database") is None
        assert find_conflict_group("The sky is blue", "The API is fast") is None
        assert find_conflict_group("We deployed on AWS", "We now run on GCP") == "cloud"

    def test_metadata_limits_are_enforced(self, store: MemoryStore) -> None:
        resolver = ConflictResolver(store, ResolutionConfig(max_metadata_keys=1))
        with pytest.raises(ValueError, match="at most 1 keys"):
            resolver.apply(ExtractedFact(text="User likes dark mode"), {"a": 1, "b": 2})

    def test_custom_decider_can_override(self, store: MemoryStore) -> None:
        resolver = ConflictResolver(store)

        def force_skip(fact: ExtractedFact, candidates: list[Any]) -> Any:
            if candidates:
                return Resolution(Action.SKIP, fact, "forced by decider", candidates[0][0].id)
            return None

        resolver.decider = force_skip
        resolver.apply(ExtractedFact(text="User prefers four spaces for indentation"))
        resolution, _ = resolver.apply(ExtractedFact(text="User uses four spaces for indentation"))
        assert resolution.action is Action.SKIP
        assert resolution.reason == "forced by decider"
        assert store.count() == 1


# -------------------------------------------------------------------- retriever
class TestRetriever:
    def test_hybrid_search_finds_relevant_memory(self, store: MemoryStore) -> None:
        postgres = store.add("User migrated the billing service to Postgres")
        store.add("User likes jazz records and old synthesizers")
        retriever = MemoryRetriever(store, RetrieverConfig(limit=5))
        hits = retriever.search("billing service Postgres migration")
        assert hits
        assert hits[0].record.id == postgres.id
        assert hits[0].score > 0.0
        assert 0.0 <= hits[0].recency <= 1.0

    def test_similarity_cutoff_drops_low_signal(self, store: MemoryStore) -> None:
        store.add("User migrated the billing service to Postgres")
        store.add("The office coffee machine is broken")
        retriever = MemoryRetriever(store, RetrieverConfig(limit=5, min_similarity=0.0))
        loose = retriever.search("Postgres")
        strict = retriever.search("Postgres", min_similarity=0.6)
        assert len(loose) >= len(strict)
        assert all(hit.similarity >= 0.6 for hit in strict)
        assert all("coffee" not in hit.record.text for hit in strict)

    def test_min_score_cutoff_can_return_nothing(self, store: MemoryStore) -> None:
        store.add("User prefers dark mode editors")
        retriever = MemoryRetriever(store, RetrieverConfig(limit=5))
        assert retriever.search("unrelated quantum physics", min_score=0.99) == []

    def test_keyword_component_matches_exact_terms(self, store: MemoryStore) -> None:
        store.add("User uses MySQL for side projects")
        retriever = MemoryRetriever(store, RetrieverConfig(limit=3))
        hits = retriever.search("MySQL")
        assert hits and hits[0].keyword_score > 0.0
        assert "MySQL" in hits[0].record.text

    def test_recency_weighting_prefers_fresh_memories(
        self, tmp_path: Path, embedder: HashingEmbedder
    ) -> None:
        db_path = str(tmp_path / "recency.db")
        store = MemoryStore(db_path=db_path, embedder=embedder)
        try:
            old = store.add("User prefers tabs for indentation in Python code")
            store.add("User prefers tabs for indentation in JavaScript code")
            # Backdate the Python memory directly in SQLite: the store has no
            # public API for falsifying timestamps.
            stale = (datetime.now(UTC) - timedelta(days=60)).isoformat()
            with sqlite3.connect(db_path) as conn:
                conn.execute("UPDATE memories SET updated_at = ? WHERE id = ?", (stale, old.id))
            retriever = MemoryRetriever(
                store,
                RetrieverConfig(limit=5, recency_weight=1.0, recency_half_life_days=1.0),
            )
            hits = retriever.search("prefers tabs for indentation")
            assert len(hits) == 2
            old_hit = next(hit for hit in hits if hit.record.id == old.id)
            assert old_hit.recency < 0.01
            assert hits[0].record.id != old.id
        finally:
            store.close()

    def test_build_context_respects_budget(self, store: MemoryStore) -> None:
        for index in range(5):
            store.add(f"User prefers dark mode editors for project number {index}")
        retriever = MemoryRetriever(store, RetrieverConfig(limit=5))
        context = retriever.build_context("dark mode editors", max_chars=120)
        assert context.startswith("[Relevant memory facts]")
        assert len(context) <= 120 + len("[Relevant memory facts]\n")
        assert retriever.build_context("") == ""
        assert retriever.build_context("dark mode", max_chars=0) == ""


# ------------------------------------------------------------------------ REST
class TestRestApi:
    @pytest.fixture()
    def client(self, bot: UnifiedMemoryBot):
        with TestClient(create_app(bot)) as test_client:
            yield test_client

    def test_healthz(self, client: TestClient) -> None:
        response = client.get("/healthz")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["extractor_mode"] == "mock"
        assert body["fts5"] is True
        assert response.headers["x-request-id"]

    def test_add_search_list_delete_flow(self, client: TestClient) -> None:
        created = client.post("/memories", json={"text": "User migrated the billing service to Postgres"})
        assert created.status_code == 201
        outcome = created.json()
        assert outcome["action"] == "ADD"
        memory_id = outcome["memory"]["id"]

        duplicate = client.post("/memories", json={"text": "User migrated the billing service to Postgres"})
        assert duplicate.status_code == 200
        assert duplicate.json()["action"] == "SKIP"

        search = client.get("/memories/search", params={"q": "Postgres billing", "limit": 3})
        assert search.status_code == 200
        body = search.json()
        assert body["count"] >= 1
        assert body["results"][0]["id"] == memory_id
        assert body["results"][0]["score"] > 0

        listing = client.get("/memories", params={"limit": 10})
        assert listing.status_code == 200
        assert listing.json()["total"] == 1

        fetched = client.get(f"/memories/{memory_id}")
        assert fetched.status_code == 200
        assert fetched.json()["text"] == "User migrated the billing service to Postgres"

        deleted = client.delete(f"/memories/{memory_id}")
        assert deleted.status_code == 204
        assert client.get(f"/memories/{memory_id}").status_code == 404
        assert client.delete(f"/memories/{memory_id}").status_code == 404

    def test_conversation_endpoint_filters_noise(self, client: TestClient) -> None:
        turns = [
            {"role": "user", "content": "I use MySQL for all my side projects."},
            {"role": "user", "content": "ok"},
            {"role": "user", "content": "We migrated to Postgres last weekend."},
            {"role": "user", "content": "try again"},
            {"role": "user", "content": "I prefer dark mode in all my editors."},
        ]
        response = client.post("/memories/conversation", json={"turns": turns})
        assert response.status_code == 201
        body = response.json()
        assert body["extracted"] == 3
        actions = [item["action"] for item in body["results"]]
        assert actions == ["ADD", "DELETE", "ADD"]

        listing = client.get("/memories").json()
        assert listing["total"] == 2
        texts = [record["text"] for record in listing["results"]]
        assert any("Postgres" in text for text in texts)
        assert not any("MySQL" in text for text in texts)

    def test_add_with_extraction_gate(self, client: TestClient) -> None:
        skipped = client.post("/memories", json={"text": "ok, makes sense", "extract": True})
        assert skipped.status_code == 200
        assert skipped.json()["action"] == "SKIP"
        kept = client.post("/memories", json={"text": "I prefer dark mode in all my editors.", "extract": True})
        assert kept.status_code == 201
        assert kept.json()["memory"]["text"] == "I prefer dark mode in all my editors"

    def test_validation_error_shape(self, client: TestClient) -> None:
        response = client.post("/memories", json={"text": "valid fact", "unexpected": 1})
        assert response.status_code == 422
        body = response.json()
        assert body["error"]["code"] == "validation_error"
        assert body["error"]["details"]["errors"]

        blank = client.post("/memories", json={"text": ""})
        assert blank.status_code == 422

    def test_not_found_shape(self, client: TestClient) -> None:
        response = client.get("/memories/does-not-exist")
        assert response.status_code == 404
        body = response.json()
        assert body["error"]["code"] == "not_found"
        assert "does-not-exist" in body["error"]["message"]

    def test_search_requires_query(self, client: TestClient) -> None:
        assert client.get("/memories/search").status_code == 422
        assert client.get("/memories/search", params={"q": ""}).status_code == 422


# ------------------------------------------------------------------------- MCP
class TestMCP:
    @pytest.fixture()
    def mcp(self, bot: UnifiedMemoryBot) -> MCPServer:
        return MCPServer(bot)

    def test_initialize_and_tools_list(self, mcp: MCPServer) -> None:
        init = mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init is not None
        assert init["result"]["protocolVersion"] == "2024-11-05"
        assert init["result"]["serverInfo"]["name"] == "unified-memory-bot"

        listing = mcp.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert listing is not None
        names = {tool["name"] for tool in listing["result"]["tools"]}
        assert {"add_memory", "search_memory", "list_memories", "add_conversation", "delete_memory"} <= names

    def test_notifications_get_no_response(self, mcp: MCPServer) -> None:
        assert mcp.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
        assert mcp.handle({"jsonrpc": "2.0", "id": 9, "method": "ping"})["result"] == {}

    def test_unknown_method_and_tool(self, mcp: MCPServer) -> None:
        missing = mcp.handle({"jsonrpc": "2.0", "id": 3, "method": "does/not/exist"})
        assert missing is not None and missing["error"]["code"] == -32601
        bad_tool = mcp.handle(
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nope", "arguments": {}}}
        )
        assert bad_tool is not None and bad_tool["error"]["code"] == -32602
        bad_args = mcp.handle(
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "add_memory", "arguments": {}}}
        )
        assert bad_args is not None and bad_args["error"]["code"] == -32602

    def test_tools_roundtrip(self, mcp: MCPServer) -> None:
        added = mcp.handle(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "add_memory", "arguments": {"text": "User migrated billing to Postgres"}},
            }
        )
        assert added is not None
        payload = json.loads(added["result"]["content"][0]["text"])
        assert payload["action"] == "ADD"

        found = mcp.handle(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "search_memory", "arguments": {"query": "billing Postgres"}},
            }
        )
        assert found is not None
        search_payload = json.loads(found["result"]["content"][0]["text"])
        assert search_payload["count"] == 1
        assert search_payload["results"][0]["id"] == payload["memory"]["id"]

    def test_stdio_subprocess_handshake(self, tmp_path: Path) -> None:
        env = dict(os.environ)
        env["UMEMB_DB_PATH"] = str(tmp_path / "mcp.db")
        env["UMEMB_EXTRACTOR"] = "mock"
        env.pop("OPENAI_API_KEY", None)
        process = subprocess.Popen(
            [sys.executable, "-m", "src.server", "--mcp"],
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        try:
            assert process.stdin is not None and process.stdout is not None

            def rpc(payload: dict[str, Any]) -> dict[str, Any]:
                process.stdin.write(json.dumps(payload) + "\n")
                process.stdin.flush()
                line = process.stdout.readline()
                assert line, "MCP server closed stdout unexpectedly"
                return json.loads(line)

            init = rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            assert init["result"]["serverInfo"]["name"] == "unified-memory-bot"
            process.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
            process.stdin.flush()

            tools = rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            assert any(tool["name"] == "add_memory" for tool in tools["result"]["tools"])

            added = rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "add_memory", "arguments": {"text": "User prefers dark mode editors"}},
                }
            )
            assert json.loads(added["result"]["content"][0]["text"])["action"] == "ADD"

            searched = rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "search_memory", "arguments": {"query": "dark mode editors"}},
                }
            )
            assert json.loads(searched["result"]["content"][0]["text"])["count"] == 1
        finally:
            process.terminate()
            process.wait(timeout=10)


# ------------------------------------------------- 5-turn evaluation scenario
FIVE_TURNS: list[str] = [
    "I use MySQL for all my side projects.",
    "ok, sounds good",
    "We migrated to Postgres last weekend.",
    "try again",
    "I prefer dark mode in all my editors.",
]


class TestFiveTurnEvaluation:
    """End-to-end eval: noise turns produce nothing; contradictions replace facts."""

    @pytest.fixture()
    def evaluated_bot(self, bot: UnifiedMemoryBot) -> UnifiedMemoryBot:
        outcomes = bot.add_conversation(FIVE_TURNS)
        assert len(outcomes) == 3, "noise turns must not produce facts"
        return bot

    def test_extraction_keeps_only_durable_facts(self, bot: UnifiedMemoryBot) -> None:
        extraction = bot.extractor.extract(FIVE_TURNS)
        assert [fact.text for fact in extraction.facts] == [
            "I use MySQL for all my side projects",
            "We migrated to Postgres last weekend",
            "I prefer dark mode in all my editors",
        ]
        assert all("ok" != fact.text.lower() for fact in extraction.facts)
        assert all("try again" not in fact.text.lower() for fact in extraction.facts)

    def test_contradiction_replaces_outdated_fact(self, evaluated_bot: UnifiedMemoryBot) -> None:
        records = evaluated_bot.list_memories()
        assert len(records) == 2
        texts = [record["text"] for record in records]
        assert any("Postgres" in text for text in texts)
        assert not any("MySQL" in text for text in texts)
        assert any("dark mode" in text for text in texts)

    def test_search_returns_current_database_only(self, evaluated_bot: UnifiedMemoryBot) -> None:
        hits = evaluated_bot.search_memory("Postgres database migration", limit=5, min_similarity=0.1)
        assert hits, "the Postgres fact should be retrievable"
        assert any("Postgres" in hit["text"] for hit in hits)
        assert all("MySQL" not in hit["text"] for hit in hits)

    def test_low_signal_query_returns_no_context(self, evaluated_bot: UnifiedMemoryBot) -> None:
        assert evaluated_bot.search_memory("try again", min_similarity=0.35) == []
        assert evaluated_bot.memory_context("try again", min_similarity=0.35) == ""

    def test_context_block_contains_current_facts(self, evaluated_bot: UnifiedMemoryBot) -> None:
        context = evaluated_bot.memory_context("Postgres migration", limit=3)
        assert context.startswith("[Relevant memory facts]")
        assert "Postgres" in context
        assert "MySQL" not in context

    def test_repeated_evaluation_is_idempotent(self, evaluated_bot: UnifiedMemoryBot) -> None:
        evaluated_bot.add_conversation(FIVE_TURNS)
        texts = [record["text"] for record in evaluated_bot.list_memories()]
        assert len(texts) == 2
        assert sum("dark mode" in text for text in texts) == 1


def test_repository_layout() -> None:
    """The documented package layout exists (guards against silent file moves)."""
    for relative in (
        "src/store.py",
        "src/extractor.py",
        "src/resolver.py",
        "src/retriever.py",
        "src/server.py",
        "tests/test_memory_eval.py",
    ):
        assert (REPO_ROOT / relative).is_file(), f"missing {relative}"


# --------------------------------------------------- production safeguards
ADVERSARIAL_FTS_QUERIES = [
    "ERR-404",
    "C++",
    "user:admin",
    "AND OR NOT",
    '"unterminated',
    "foo*bar",
    "(",
    ")",
    "{col:val}",
    "NEAR(a b)",
    "a:b AND c*",
    "-",
    "+",
    "*",
    '""',
    "'; DROP TABLE memories; --",
]


class TestFtsSanitization:
    @pytest.fixture()
    def log_store(self, store: MemoryStore) -> MemoryStore:
        store.add("ERR-404 appears in the proxy logs")
        store.add("The C++ client crashes on startup")
        store.add("user:admin login fails after rotation")
        return store

    @pytest.mark.parametrize(
        ("query", "expected"),
        [("ERR-404", "ERR-404"), ("C++", "C++"), ("user:admin", "user:admin")],
    )
    def test_special_character_queries_match(
        self, log_store: MemoryStore, query: str, expected: str
    ) -> None:
        hits = log_store.keyword_search(query)
        assert hits, f"{query!r} should match a stored memory"
        assert any(expected in record.text for record, _ in hits)

    @pytest.mark.parametrize("query", ADVERSARIAL_FTS_QUERIES)
    def test_arbitrary_queries_never_raise(self, log_store: MemoryStore, query: str) -> None:
        assert isinstance(log_store.keyword_search(query), list)
        retriever = MemoryRetriever(log_store)
        assert isinstance(retriever.search(query), list)

    def test_queries_are_scoped_and_safe(self, log_store: MemoryStore) -> None:
        assert log_store.keyword_search("ERR-404", namespace="other-ns") == []
        assert log_store.keyword_search("C++", namespace="other-ns") == []

    def test_sanitizer_quotes_every_token(self) -> None:
        assert sanitize_fts_query("ERR-404") == '"err" "404"'
        assert sanitize_fts_query("C++") == '"c"'
        assert sanitize_fts_query("user:admin") == '"user" "admin"'
        assert sanitize_fts_query('a "b" c:d') == '"a" "b" "c" "d"'
        assert sanitize_fts_query("***") == ""
        assert sanitize_fts_query("") == ""
        # Token cap keeps pathological queries bounded (32 tokens, 2 quotes each).
        assert sanitize_fts_query("x " * 100).count('"') == 64


class TestNamespaceIsolation:
    def test_store_scopes_reads_and_writes(self, store: MemoryStore) -> None:
        record_a = store.add("User prefers dark mode editors", namespace="proj-a")
        record_b = store.add("User prefers dark mode editors", namespace="proj-b")
        assert record_a.id != record_b.id
        assert [r.id for r in store.list_memories(namespace="proj-a")] == [record_a.id]

        # Cross-namespace access is denied rather than silently granted.
        assert store.get(record_a.id, namespace="proj-b") is None
        assert store.delete(record_a.id, namespace="proj-b") is False
        assert store.get(record_a.id, namespace="proj-a") is not None

        assert store.count("proj-a") == 1
        assert store.count("proj-b") == 1
        assert store.count() == 2
        assert [
            record.id
            for record, _ in store.vector_search(query_text="dark mode", namespace="proj-a")
        ] == [record_a.id]
        assert [
            record.id
            for record, _ in store.keyword_search("dark", namespace="proj-a")
        ] == [record_a.id]

    def test_retriever_scopes_search_and_context(self, store: MemoryStore) -> None:
        store.add("We use MySQL for billing", namespace="proj-a")
        store.add("We use Postgres for billing", namespace="proj-b")
        retriever = MemoryRetriever(store)
        hits = retriever.search("billing database", namespace="proj-a")
        assert hits and all(hit.record.namespace == "proj-a" for hit in hits)
        context = retriever.build_context("billing", namespace="proj-a")
        assert "MySQL" in context
        assert "Postgres" not in context

    @pytest.mark.parametrize("bad", ["", "bad ns", "../etc", "a/b", "-lead", "x" * 65])
    def test_invalid_namespace_rejected(self, store: MemoryStore, bad: str) -> None:
        with pytest.raises(ValueError):
            store.add("some durable fact", namespace=bad)
        with pytest.raises(ValueError):
            validate_namespace(bad)

    def test_rest_namespaces(self, bot: UnifiedMemoryBot) -> None:
        with TestClient(create_app(bot)) as client:
            created = client.post(
                "/memories", json={"text": "User prefers tabs", "namespace": "proj-a"}
            )
            assert created.status_code == 201
            assert created.json()["namespace"] == "proj-a"
            memory_id = created.json()["memory"]["id"]

            client.post("/memories", json={"text": "User prefers spaces", "namespace": "proj-b"})

            assert client.get("/memories", params={"namespace": "proj-a"}).json()["total"] == 1
            assert client.get("/memories").json()["total"] == 0
            search = client.get(
                "/memories/search", params={"q": "tabs", "namespace": "proj-b"}
            ).json()
            assert search["namespace"] == "proj-b"
            # Nothing from proj-a may leak into a proj-b search, even at cutoff 0.
            assert all(result["namespace"] == "proj-b" for result in search["results"])
            assert all(result["id"] != memory_id for result in search["results"])
            strict = client.get(
                "/memories/search",
                params={"q": "tabs", "namespace": "proj-b", "min_similarity": 0.8},
            ).json()
            assert strict["count"] == 0

            assert (
                client.get(f"/memories/{memory_id}", params={"namespace": "proj-b"}).status_code
                == 404
            )
            visible = client.get(f"/memories/{memory_id}", params={"namespace": "proj-a"})
            assert visible.status_code == 200
            assert visible.json()["namespace"] == "proj-a"
            assert client.get("/memories", params={"namespace": "bad ns"}).status_code == 422
            assert (
                client.post(
                    "/memories", json={"text": "fact", "namespace": "bad ns"}
                ).status_code
                == 422
            )

    def test_mcp_namespaces(self, bot: UnifiedMemoryBot) -> None:
        mcp = MCPServer(bot)

        def call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            response = mcp.handle(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": name, "arguments": arguments},
                }
            )
            assert response is not None
            return response

        added = call("add_memory", {"text": "User migrated billing to Postgres", "namespace": "ns-one"})
        payload = json.loads(added["result"]["content"][0]["text"])
        assert payload["namespace"] == "ns-one"

        other = call("search_memory", {"query": "billing Postgres", "namespace": "ns-two"})
        assert json.loads(other["result"]["content"][0]["text"])["count"] == 0

        default_list = call("list_memories", {})
        assert json.loads(default_list["result"]["content"][0]["text"])["total"] == 0

        bad = call("search_memory", {"query": "billing", "namespace": "bad ns"})
        assert bad["error"]["code"] == -32602

    def test_mcp_tool_schemas_expose_namespace(self) -> None:
        mcp = MCPServer(UnifiedMemoryBot(store=MemoryStore(":memory:", HashingEmbedder()), extractor=FactExtractor(mode="mock")))
        response = mcp.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert response is not None
        for tool in response["result"]["tools"]:
            assert "namespace" in tool["inputSchema"]["properties"], tool["name"]


class TestAbstention:
    def test_unseen_topic_returns_no_results(self, store: MemoryStore) -> None:
        store.add("User prefers dark mode editors")
        store.add("We use Postgres for billing")
        retriever = MemoryRetriever(store, RetrieverConfig(limit=5))
        unseen = "quantum chromodynamics lattice simulation"
        assert retriever.search(unseen, min_similarity=0.35) == []
        assert retriever.search(unseen, min_score=0.4) == []
        assert retriever.build_context(unseen, min_similarity=0.35) == ""
        # Control: a seen topic still returns hits.
        assert retriever.search("Postgres billing", min_similarity=0.2)

    def test_empty_namespace_abstains(self, bot: UnifiedMemoryBot) -> None:
        bot.add_memory("User prefers dark mode editors", namespace="proj-a")
        assert bot.search_memory("dark mode", min_similarity=0.2, namespace="proj-empty") == []
        assert bot.memory_context("dark mode", namespace="proj-empty") == ""
        assert bot.search_memory("dark mode", min_similarity=0.2, namespace="proj-a")


class TestScopedCoexistence:
    def test_conflict_resolution_stays_inside_namespace(self, bot: UnifiedMemoryBot) -> None:
        bot.add_conversation(["We use MySQL for the billing service."], namespace="proj-a")
        bot.add_conversation(["We use MySQL for the billing service."], namespace="proj-b")

        outcomes = bot.add_conversation(
            ["We migrated to Postgres last weekend."], namespace="proj-b"
        )
        assert any(outcome.action is Action.DELETE for outcome in outcomes)

        texts_a = [record["text"] for record in bot.list_memories(namespace="proj-a")]
        texts_b = [record["text"] for record in bot.list_memories(namespace="proj-b")]
        assert any("MySQL" in text for text in texts_a), "other namespaces must not be touched"
        assert not any("MySQL" in text for text in texts_b)
        assert any("Postgres" in text for text in texts_b)
        assert bot.store.count("proj-a") == 1

    def test_same_fact_in_two_namespaces_is_not_a_conflict(self, bot: UnifiedMemoryBot) -> None:
        first = bot.add_memory("User prefers dark mode editors", namespace="proj-a")
        second = bot.add_memory("User prefers dark mode editors", namespace="proj-b")
        assert first.action is Action.ADD
        assert second.action is Action.ADD
        assert bot.store.count("proj-a") == 1
        assert bot.store.count("proj-b") == 1


class TestRequestIdLogging:
    @staticmethod
    def _record(message: str = "message") -> logging.LogRecord:
        return logging.LogRecord("test", logging.INFO, __file__, 1, message, (), None)

    def test_filter_reads_context_var(self) -> None:
        log_filter = RequestIdFilter()
        token = _request_id_var.set("req-1")
        try:
            record = self._record()
            assert log_filter.filter(record) is True
            assert record.request_id == "req-1"
        finally:
            _request_id_var.reset(token)

        assert _request_id_var.get() == ""
        after = self._record()
        assert log_filter.filter(after) is True
        assert after.request_id == ""

    def test_explicit_request_id_is_preserved(self) -> None:
        log_filter = RequestIdFilter()
        record = self._record()
        record.request_id = "from-extra"
        token = _request_id_var.set("ctx-id")
        try:
            assert log_filter.filter(record) is True
            assert record.request_id == "from-extra"
        finally:
            _request_id_var.reset(token)

    def test_concurrent_tasks_do_not_leak(self) -> None:
        results: list[Any] = []

        async def worker(value: str) -> None:
            token = _request_id_var.set(value)
            try:
                await asyncio.sleep(0)
                results.append((value, _request_id_var.get()))
            finally:
                _request_id_var.reset(token)

        async def run() -> None:
            await asyncio.gather(*(worker(f"req-{index}") for index in range(20)))

        asyncio.run(run())
        assert sorted(results) == sorted((f"req-{index}", f"req-{index}") for index in range(20))
        assert _request_id_var.get() == ""

    def test_rest_response_carries_request_id(self, bot: UnifiedMemoryBot) -> None:
        with TestClient(create_app(bot)) as client:
            response = client.get("/healthz", headers={"x-request-id": "abc123"})
            assert response.status_code == 200
            assert response.headers["x-request-id"] == "abc123"


class TestLazyStartup:
    def test_import_has_no_side_effects(self, tmp_path: Path) -> None:
        (tmp_path / ".env").write_text("UMEMB_DB_PATH=side_effect.db\n", encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        env.pop("UMEMB_DB_PATH", None)
        code = (
            "import os, src.server as server;"
            "print(hasattr(server, 'app'));"
            "print(server._app is None);"
            "print(os.environ.get('UMEMB_DB_PATH', 'unset'));"
            "print(os.path.exists('side_effect.db'))"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == ["False", "True", "unset", "False"]

    def test_get_app_builds_application_lazily(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        import src.server as server_module

        monkeypatch.setattr(server_module, "_app", None)
        monkeypatch.setenv("UMEMB_DB_PATH", str(tmp_path / "lazy.db"))
        first = server_module.get_app()
        assert server_module.get_app() is first
        assert not (tmp_path / "lazy.db").exists(), "database opens on first request, not at startup"


class TestSqliteSafeguards:
    def test_wal_and_busy_timeout(self, tmp_path: Path, embedder: HashingEmbedder) -> None:
        store = MemoryStore(db_path=str(tmp_path / "wal.db"), embedder=embedder)
        try:
            journal_mode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]
            busy_timeout = store._conn.execute("PRAGMA busy_timeout").fetchone()[0]
            assert str(journal_mode).lower() == "wal"
            assert int(busy_timeout) == 5000
        finally:
            store.close()

    def test_legacy_database_gains_namespace_column(
        self, tmp_path: Path, embedder: HashingEmbedder
    ) -> None:
        db_path = tmp_path / "legacy.db"
        with sqlite3.connect(db_path) as conn:
            conn.executescript(
                "CREATE TABLE memories ("
                " id TEXT PRIMARY KEY,"
                " text TEXT NOT NULL,"
                " embedding BLOB,"
                " metadata TEXT NOT NULL DEFAULT '{}',"
                " created_at TEXT NOT NULL,"
                " updated_at TEXT NOT NULL);"
            )
            conn.execute(
                "INSERT INTO memories (id, text, embedding, metadata, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    "legacy-1",
                    "User prefers tabs",
                    None,
                    "{}",
                    "2026-01-01T00:00:00+00:00",
                    "2026-01-01T00:00:00+00:00",
                ),
            )
        store = MemoryStore(db_path=str(db_path), embedder=embedder)
        try:
            record = store.get("legacy-1")
            assert record is not None
            assert record.namespace == DEFAULT_NAMESPACE
            assert store.count(DEFAULT_NAMESPACE) == 1
        finally:
            store.close()


class TestFastEmbedBackend:
    def test_lazy_import_and_delegation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import types

        calls: list[str] = []

        class FakeTextEmbedding:
            def __init__(self, model_name: str) -> None:
                calls.append(model_name)

            def embed(self, texts: list[str]) -> list[list[float]]:
                return [[float(len(text)), 1.0, 0.5] for text in texts]

        fake_module = types.ModuleType("fastembed")
        fake_module.TextEmbedding = FakeTextEmbedding  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "fastembed", fake_module)

        embedder = FastEmbedEmbedder()
        assert embedder.dim == 384
        assert calls == [], "model loading must be deferred until first embed"
        assert embedder.embed(["hello", "world!"]) == [[5.0, 1.0, 0.5], [6.0, 1.0, 0.5]]
        assert calls == ["BAAI/bge-small-en-v1.5"]

    def test_missing_package_has_clear_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "fastembed", None)
        embedder = FastEmbedEmbedder()
        with pytest.raises(RuntimeError, match="fastembed"):
            embedder.embed(["hello"])

    def test_factory_selects_backend(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("UMEMB_EMBEDDING_PROVIDER", "fastembed")
        embedder = get_embedder_from_env()
        assert isinstance(embedder, FastEmbedEmbedder)
        assert embedder.dim == 384

        monkeypatch.setenv("UMEMB_EMBEDDING_PROVIDER", "hashing")
        assert isinstance(get_embedder_from_env(), HashingEmbedder)


# ------------------------------------------ scoped facts and supersede lineage
class TestScopedFactCoexistence:
    def test_scope_predicate(self) -> None:
        assert scopes_differ("We use MySQL in dev", "We use Postgres in prod") is True
        assert scopes_differ("The API runs in the cloud", "The CDN runs at the edge") is True
        assert scopes_differ("Staging server on AWS", "Staging server on AWS in the EU") is False
        assert scopes_differ("We use Postgres", "We use MySQL") is False

    def test_dev_and_prod_facts_coexist(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        first, _ = resolver.apply(ExtractedFact(text="We use MySQL in dev."))
        second, _ = resolver.apply(ExtractedFact(text="We use Postgres in prod."))
        assert first.action is Action.ADD
        assert second.action is Action.ADD, "different environments are not a contradiction"
        assert store.count() == 2
        assert {record.text for record in store.list_memories()} == {
            "We use MySQL in dev.",
            "We use Postgres in prod.",
        }

    def test_cloud_and_edge_facts_coexist(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        resolver.apply(ExtractedFact(text="The API runs on AWS in the cloud."))
        resolution, _ = resolver.apply(
            ExtractedFact(text="We moved the CDN to the edge on Cloudflare.")
        )
        assert resolution.action is Action.ADD
        assert store.count() == 2

    def test_same_scope_still_supersedes(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        old, _ = resolver.apply(ExtractedFact(text="We use MySQL in prod."))
        resolution, record = resolver.apply(ExtractedFact(text="We migrated prod to Postgres."))
        assert resolution.action is Action.DELETE
        assert old.result_id in resolution.removed_ids
        assert resolution.superseded_by == record.id
        assert store.count() == 1
        assert store.superseded_by(old.result_id) == record.id


class TestSupersededLineage:
    def test_conflict_sets_superseded_by_pointer(
        self, resolver: ConflictResolver, store: MemoryStore
    ) -> None:
        old, _ = resolver.apply(ExtractedFact(text="I use MySQL for all my side projects."))
        resolution, record = resolver.apply(
            ExtractedFact(text="We migrated to Postgres last weekend.")
        )
        assert resolution.action is Action.DELETE
        assert resolution.superseded_by == record.id

        # The old fact is gone from active retrieval...
        assert store.get(old.result_id) is None
        assert store.keyword_search("MySQL") == []
        assert all("MySQL" not in item.text for item in store.list_memories())

        # ...but its lineage is recorded, both backwards and forwards.
        assert store.superseded_by(old.result_id) == record.id
        lineage = store.lineage(superseded_by=record.id)
        assert len(lineage) == 1
        assert lineage[0]["memory_id"] == old.result_id
        assert "MySQL" in lineage[0]["text"]
        assert lineage[0]["namespace"] == DEFAULT_NAMESPACE
        assert record.metadata.get("supersedes") == [old.result_id]

    def test_lineage_is_namespace_scoped(self, resolver: ConflictResolver, store: MemoryStore) -> None:
        old, _ = resolver.apply(ExtractedFact(text="We use MySQL for billing."), namespace="proj-a")
        _, record = resolver.apply(
            ExtractedFact(text="We migrated to Postgres for billing."), namespace="proj-a"
        )
        assert store.superseded_by(old.result_id, namespace="proj-a") == record.id
        assert store.superseded_by(old.result_id, namespace="proj-b") is None
        assert store.lineage(namespace="proj-b") == []

    def test_supersede_ignores_foreign_namespace_ids(
        self, resolver: ConflictResolver, store: MemoryStore
    ) -> None:
        foreign, _ = resolver.apply(ExtractedFact(text="We use MySQL for billing."), namespace="proj-b")
        replacement, _ = resolver.apply(
            ExtractedFact(text="We use Postgres for analytics."), namespace="proj-a"
        )
        assert replacement.result_id is not None
        assert (
            store.supersede([foreign.result_id], replacement.result_id, namespace="proj-a") == []
        )
        assert store.get(foreign.result_id, namespace="proj-b") is not None
        assert store.superseded_by(foreign.result_id, namespace="proj-b") is None

    def test_rest_reports_lineage(self, bot: UnifiedMemoryBot) -> None:
        with TestClient(create_app(bot)) as client:
            first = client.post("/memories", json={"text": "We use MySQL for billing."})
            old_id = first.json()["memory"]["id"]
            second = client.post("/memories", json={"text": "We migrated to Postgres for billing."})
            outcome = second.json()
            new_id = outcome["memory"]["id"]
            assert outcome["action"] == "DELETE"
            assert outcome["superseded_by"] == new_id
            assert old_id in outcome["removed_ids"]

            lineage = client.get(f"/memories/{new_id}/lineage").json()
            assert lineage["count"] == 1
            assert lineage["results"][0]["memory_id"] == old_id

            stale = client.get(f"/memories/{old_id}")
            assert stale.status_code == 200
            assert stale.json()["status"] == "superseded"
            assert stale.json()["superseded_by"] == new_id

    def test_lineage_is_bidirectional_across_a_chain(self, bot: UnifiedMemoryBot) -> None:
        with TestClient(create_app(bot)) as client:
            first_id = client.post(
                "/memories", json={"text": "We use MySQL for billing."}
            ).json()["memory"]["id"]
            second_id = client.post(
                "/memories", json={"text": "We migrated to Postgres for billing."}
            ).json()["memory"]["id"]
            third = client.post(
                "/memories", json={"text": "We migrated to CockroachDB for billing."}
            ).json()
            third_id = third["memory"]["id"]
            assert third["action"] == "DELETE"
            assert second_id in third["removed_ids"]

            # The chain is now first -> second -> third. Each id, old or new,
            # resolves to the same two superseded rows, newest first.
            for memory_id in (first_id, second_id, third_id):
                chain = client.get(f"/memories/{memory_id}/lineage").json()
                assert chain["count"] == 2, memory_id
                assert {entry["memory_id"] for entry in chain["results"]} == {
                    first_id,
                    second_id,
                }
                assert chain["results"][0]["memory_id"] == second_id
                assert chain["results"][0]["superseded_by"] == third_id
                assert chain["results"][1]["superseded_by"] == second_id


class TestMCPStdioDiscipline:
    def test_stdout_is_pure_json_rpc(self, tmp_path: Path) -> None:
        env = dict(os.environ)
        env["UMEMB_DB_PATH"] = str(tmp_path / "mcp-stdio.db")
        env["UMEMB_EXTRACTOR"] = "mock"
        env.pop("OPENAI_API_KEY", None)
        process = subprocess.Popen(
            [sys.executable, "-m", "src.server", "--mcp"],
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "add_memory",
                    "arguments": {"text": "User prefers dark mode editors", "namespace": "stdio-ns"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "search_memory",
                    "arguments": {"query": "dark mode", "namespace": "stdio-ns"},
                },
            },
        ]
        leftover = ""
        stderr_output = ""
        try:
            assert process.stdin is not None and process.stdout is not None
            for request in requests:
                process.stdin.write(json.dumps(request) + "\n")
                process.stdin.flush()

            responses = []
            for _ in requests:
                line = process.stdout.readline()
                assert line, "MCP server closed stdout early"
                responses.append(json.loads(line))

            assert [response["id"] for response in responses] == [1, 2, 3, 4, 5]
            assert all(response["jsonrpc"] == "2.0" for response in responses)
            assert responses[1]["result"] == {}
            assert {tool["name"] for tool in responses[2]["result"]["tools"]} >= {
                "add_memory",
                "search_memory",
            }
            added = json.loads(responses[3]["result"]["content"][0]["text"])
            assert added["action"] == "ADD"
            assert added["namespace"] == "stdio-ns"
            found = json.loads(responses[4]["result"]["content"][0]["text"])
            assert found["count"] == 1

            process.stdin.close()
            leftover = process.stdout.read()
        finally:
            process.terminate()
            process.wait(timeout=10)
            if process.stderr is not None:
                stderr_output = process.stderr.read()

        assert leftover.strip() == "", f"unexpected non-protocol stdout: {leftover!r}"
        # Logs go to stderr, never stdout.
        assert "MCP server listening on stdio" in stderr_output
        assert "stdio-ns" not in leftover

    def test_stdout_handler_redirection(self) -> None:
        from src.server import _redirect_stdout_handlers_to_stderr

        root = logging.getLogger()
        original = list(root.handlers)
        rogue = logging.StreamHandler(sys.stdout)
        try:
            root.addHandler(rogue)
            _redirect_stdout_handlers_to_stderr()
            assert rogue.stream is sys.stderr
        finally:
            root.removeHandler(rogue)
            root.handlers = original


class TestExtractorDegradationAtTheApi:
    def test_llm_timeout_falls_back_instead_of_500(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def timeout_post(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise TimeoutError("upstream timed out")

        extractor = FactExtractor(
            mode="llm", llm=LLMExtractor(api_key="test-key", http_post=timeout_post)
        )
        bot = UnifiedMemoryBot(
            store=MemoryStore(":memory:", HashingEmbedder()),
            extractor=extractor,
        )
        with TestClient(create_app(bot)) as client:
            response = client.post(
                "/memories/conversation",
                json={"turns": ["I prefer dark mode in all my editors.", "ok"]},
            )
            assert response.status_code == 201
            body = response.json()
            assert body["extracted"] == 1
            assert body["results"][0]["action"] == "ADD"


class TestMCPStreamableHttp:
    @pytest.fixture()
    def client(self, bot: UnifiedMemoryBot):
        with TestClient(create_app(bot)) as test_client:
            yield test_client

    def test_initialize_over_http(self, client: TestClient) -> None:
        response = client.post(
            "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
        )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/json")
        body = response.json()
        assert body["jsonrpc"] == "2.0"
        assert body["id"] == 1
        assert body["result"]["protocolVersion"] == "2024-11-05"
        assert body["result"]["serverInfo"]["name"] == "unified-memory-bot"

    def test_notification_returns_202_with_empty_body(self, client: TestClient) -> None:
        response = client.post(
            "/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"}
        )
        assert response.status_code == 202
        assert response.content == b""

    def test_tools_list_and_call_share_the_rest_engine(self, client: TestClient) -> None:
        listing = client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert listing.status_code == 200
        names = {tool["name"] for tool in listing.json()["result"]["tools"]}
        assert {"add_memory", "search_memory", "list_memories"} <= names

        added = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "add_memory",
                    "arguments": {"text": "The edge gateway runs on Azure IoT Edge."},
                },
            },
        )
        assert added.status_code == 200
        assert added.json()["result"]["isError"] is False

        via_rest = client.get("/memories").json()
        assert via_rest["total"] == 1
        assert via_rest["results"][0]["text"] == "The edge gateway runs on Azure IoT Edge."

        searched = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "search_memory", "arguments": {"query": "edge gateway"}},
            },
        )
        payload = json.loads(searched.json()["result"]["content"][0]["text"])
        assert payload["results"][0]["text"] == "The edge gateway runs on Azure IoT Edge."

    def test_ping_and_unknown_method(self, client: TestClient) -> None:
        ping = client.post("/mcp", json={"jsonrpc": "2.0", "id": 5, "method": "ping"})
        assert ping.status_code == 200
        assert ping.json()["result"] == {}

        unknown = client.post("/mcp", json={"jsonrpc": "2.0", "id": 6, "method": "nope/nope"})
        assert unknown.status_code == 200
        assert unknown.json()["error"]["code"] == -32601

    def test_invalid_body_is_rejected(self, client: TestClient) -> None:
        bad_json = client.post(
            "/mcp", content=b"{not json", headers={"content-type": "application/json"}
        )
        assert bad_json.status_code == 400
        assert bad_json.json()["error"]["code"] == -32700

        not_object = client.post("/mcp", json=[1, 2, 3])
        assert not_object.status_code == 400
        assert not_object.json()["error"]["code"] == -32600

        wrong_version = client.post("/mcp", json={"id": 1, "method": "ping"})
        assert wrong_version.status_code == 400
        assert wrong_version.json()["error"]["code"] == -32600

    def test_origin_guard_allows_localhost(self, client: TestClient) -> None:
        for origin in ("http://localhost:3000", "http://127.0.0.1:8000"):
            response = client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                headers={"origin": origin},
            )
            assert response.status_code == 200, origin

    def test_origin_guard_blocks_foreign_origin(self, client: TestClient) -> None:
        response = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={"origin": "https://evil.example"},
        )
        assert response.status_code == 403
        body = response.json()
        assert body["error"]["code"] == "origin_not_allowed"

    def test_configured_origins_replace_defaults(
        self, bot: UnifiedMemoryBot, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("UMEMB_ALLOWED_ORIGINS", "https://app.example.com, https://admin.example.com/")
        with TestClient(create_app(bot)) as client:
            allowed = client.post(
                "/memories",
                json={"text": "Deploys go through GitHub Actions."},
                headers={"origin": "https://app.example.com"},
            )
            assert allowed.status_code == 201
            blocked = client.get("/memories", headers={"origin": "http://localhost:5173"})
            assert blocked.status_code == 403


class TestApiKeyAuth:
    # Never hard-code the token: read it from the environment, and fall back to
    # a fresh random value per run so CI and local runs need no configuration.
    API_KEY = os.environ.get("UMEMB_TEST_API_KEY") or f"test-bearer-{secrets.token_hex(16)}"

    @pytest.fixture()
    def client(self, bot: UnifiedMemoryBot, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("UMEMB_API_KEY", self.API_KEY)
        with TestClient(create_app(bot)) as test_client:
            yield test_client

    def test_missing_token_is_401(self, client: TestClient) -> None:
        response = client.get("/memories")
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "unauthorized"
        assert response.headers["www-authenticate"].startswith("Bearer")

    def test_wrong_scheme_and_wrong_key_are_401(self, client: TestClient) -> None:
        basic = client.get("/memories", headers={"authorization": f"Basic {self.API_KEY}"})
        assert basic.status_code == 401
        wrong = client.get("/memories", headers={"authorization": "Bearer not-the-key"})
        assert wrong.status_code == 401

    def test_correct_token_is_200(self, client: TestClient) -> None:
        headers = {"authorization": f"Bearer {self.API_KEY}"}
        created = client.post(
            "/memories", json={"text": "We deploy on Fridays only."}, headers=headers
        )
        assert created.status_code == 201
        assert client.get("/memories", headers=headers).json()["total"] == 1
        mcp = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers=headers,
        )
        assert mcp.status_code == 200

    def test_healthz_is_exempt(self, client: TestClient) -> None:
        assert client.get("/healthz").status_code == 200

    def test_open_when_key_unset(self, bot: UnifiedMemoryBot) -> None:
        with TestClient(create_app(bot)) as open_client:
            assert open_client.get("/healthz").status_code == 200
            assert open_client.get("/memories").status_code == 200


class TestJsonlBackup:
    def _seed(self, bot: UnifiedMemoryBot, namespace: str) -> str:
        old = bot.add_memory("I use MySQL for all my side projects.", namespace=namespace)
        assert old.memory is not None
        updated = bot.add_memory("We migrated to Postgres last weekend.", namespace=namespace)
        assert updated.memory is not None
        bot.add_memory("The edge gateway runs on Azure IoT Edge.", namespace=namespace)
        return updated.memory["id"]

    def test_export_streams_ndjson(self, bot: UnifiedMemoryBot) -> None:
        current_id = self._seed(bot, "src")
        with TestClient(create_app(bot)) as client:
            response = client.get("/memories/export", params={"namespace": "src"})
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("application/x-ndjson")
            assert "attachment" in response.headers["content-disposition"]
            lines = [json.loads(line) for line in response.text.splitlines() if line.strip()]
        assert [line["type"] for line in lines] == ["memory", "memory", "lineage"]
        assert all(line["namespace"] == "src" for line in lines)
        lineage = lines[-1]
        assert lineage["superseded_by"] == current_id
        assert "MySQL" in lineage["text"]
        assert len(lines[0]["embedding"]) == EMBEDDER_DIM

    def test_roundtrip_preserves_facts_and_lineage(self, bot: UnifiedMemoryBot) -> None:
        current_id = self._seed(bot, "src")
        with TestClient(create_app(bot)) as client:
            exported = client.get(
                "/memories/export", params={"namespace": "src", "include_embeddings": False}
            ).text

        target = UnifiedMemoryBot(
            store=MemoryStore(":memory:", HashingEmbedder(dim=EMBEDDER_DIM)),
            extractor=FactExtractor(mode="mock"),
        )
        with TestClient(create_app(target)) as client:
            imported = client.post(
                "/memories/import",
                content=exported.encode("utf-8"),
                headers={"content-type": "application/x-ndjson"},
            )
            assert imported.status_code == 200
            body = imported.json()
            assert body["memories"] == 2
            assert body["lineage"] == 1
            assert body["records"] == 3

            listing = client.get("/memories", params={"namespace": "src"}).json()
            assert listing["total"] == 2
            texts = {record["text"] for record in listing["results"]}
            assert texts == {
                "We migrated to Postgres last weekend.",
                "The edge gateway runs on Azure IoT Edge.",
            }

            lineage = client.get(f"/memories/{current_id}/lineage", params={"namespace": "src"})
            assert lineage.status_code == 200
            assert lineage.json()["count"] == 1
            assert "MySQL" in lineage.json()["results"][0]["text"]

            search = client.get(
                "/memories/search", params={"q": "Postgres", "namespace": "src"}
            )
            assert search.status_code == 200
            assert search.json()["results"][0]["text"] == "We migrated to Postgres last weekend."

    def test_import_can_retarget_namespace(self, bot: UnifiedMemoryBot) -> None:
        self._seed(bot, "src")
        with TestClient(create_app(bot)) as client:
            exported = client.get("/memories/export", params={"namespace": "src"}).text
            imported = client.post(
                "/memories/import",
                params={"namespace": "migrated"},
                content=exported.encode("utf-8"),
            )
            assert imported.status_code == 200
            assert imported.json()["namespace"] == "migrated"
            assert client.get("/memories", params={"namespace": "migrated"}).json()["total"] == 2
            # Retargeting copies: the ids are already taken in "src", so the
            # imported rows get fresh ids and the source namespace is untouched.
            assert client.get("/memories", params={"namespace": "src"}).json()["total"] == 2

    def test_import_into_other_namespace_keeps_ids_and_links(self, bot: UnifiedMemoryBot) -> None:
        current_id = self._seed(bot, "src")
        with TestClient(create_app(bot)) as client:
            exported = client.get("/memories/export", params={"namespace": "src"}).text
            records = [json.loads(line) for line in exported.splitlines() if line.strip()]
            old_id = records[-1]["id"]
            assert records[-1]["superseded_by"] == current_id

            imported = client.post(
                "/memories/import",
                params={"namespace": "migrated"},
                content=exported.encode("utf-8"),
            )
            assert imported.status_code == 200
            assert imported.json()["memories"] == 2
            assert imported.json()["lineage"] == 1

            migrated = client.get("/memories", params={"namespace": "migrated"}).json()
            migrated_ids = {record["id"] for record in migrated["results"]}
            assert len(migrated_ids) == 2
            # Both superseded ids were already in "src", so every imported row
            # was remapped rather than overwriting the originals.
            assert current_id not in migrated_ids
            assert old_id not in migrated_ids

            # The intra-batch supersession link follows the remapped ids.
            new_current = next(
                record["id"]
                for record in migrated["results"]
                if "Postgres" in record["text"]
            )
            chain = client.get(
                f"/memories/{new_current}/lineage", params={"namespace": "migrated"}
            ).json()
            assert chain["count"] == 1
            assert "MySQL" in chain["results"][0]["text"]
            assert chain["results"][0]["memory_id"] not in (old_id, current_id)
            assert chain["results"][0]["superseded_by"] == new_current

            # The originals are exactly as exported: same ids, same lineage.
            source = client.get("/memories", params={"namespace": "src"}).json()
            assert source["total"] == 2
            assert current_id in {record["id"] for record in source["results"]}
            original_chain = client.get(
                f"/memories/{current_id}/lineage", params={"namespace": "src"}
            ).json()
            assert original_chain["count"] == 1
            assert original_chain["results"][0]["memory_id"] == old_id
            assert original_chain["results"][0]["superseded_by"] == current_id
            assert client.get(f"/memories/{old_id}", params={"namespace": "src"}).json()[
                "superseded_by"
            ] == current_id

    def test_import_is_idempotent(self, bot: UnifiedMemoryBot) -> None:
        self._seed(bot, "src")
        with TestClient(create_app(bot)) as client:
            exported = client.get("/memories/export", params={"namespace": "src"}).text
            first = client.post("/memories/import", content=exported.encode("utf-8"))
            second = client.post("/memories/import", content=exported.encode("utf-8"))
            assert (first.status_code, second.status_code) == (200, 200)
            assert client.get("/memories", params={"namespace": "src"}).json()["total"] == 2

    def test_malformed_import_rolls_back(self, bot: UnifiedMemoryBot) -> None:
        payload = (
            json.dumps({"type": "memory", "id": "abc123", "text": "Valid fact.", "namespace": "src"})
            + "\n{broken json\n"
        )
        with TestClient(create_app(bot)) as client:
            response = client.post("/memories/import", content=payload.encode("utf-8"))
            assert response.status_code == 400
            assert "line 2" in response.json()["error"]["message"]
            assert client.get("/memories", params={"namespace": "src"}).json()["total"] == 0

        empty = TestClient(create_app(bot)).post("/memories/import", content=b"")
        assert empty.status_code == 400

    def test_lineage_endpoint_has_openapi_example(self, bot: UnifiedMemoryBot) -> None:
        with TestClient(create_app(bot)) as client:
            spec = client.get("/openapi.json").json()
        schema = spec["components"]["schemas"]["LineageResponse"]
        assert schema["examples"][0]["namespace"] == "acme-api"
        add_schema = spec["components"]["schemas"]["AddMemoryRequest"]
        assert add_schema["examples"][0]["text"].startswith("User migrated")
        convo_schema = spec["components"]["schemas"]["ConversationRequest"]
        assert convo_schema["examples"][0]["turns"]
        lineage_op = spec["paths"]["/memories/{memory_id}/lineage"]["get"]
        assert lineage_op["responses"]["200"]["content"]["application/json"]["schema"]


class TestVectorMatrixCache:
    """The per-namespace float32 cache must never serve a stale matrix."""

    def _ids(self, store: MemoryStore, query: str, namespace: str = DEFAULT_NAMESPACE) -> set[str]:
        return {record.id for record, _ in store.vector_search(query_text=query, limit=10, namespace=namespace)}

    def test_cache_is_populated_lazily_and_reused(self, store: MemoryStore) -> None:
        store.add("The billing worker retries failed invoices every ten minutes.")
        assert store._vector_cache == {}
        store.vector_search(query_text="billing worker retries", limit=5)
        assert DEFAULT_NAMESPACE in store._vector_cache
        first = store._vector_cache[DEFAULT_NAMESPACE]
        store.vector_search(query_text="billing worker retries", limit=5)
        assert store._vector_cache[DEFAULT_NAMESPACE] is first

    def test_add_is_visible_to_the_next_search(self, store: MemoryStore) -> None:
        store.add("The ledger service stores journals in Postgres.")
        store.vector_search(query_text="where are journals stored", limit=5)
        fresh = store.add("The lunar telemetry archive rotates credentials hourly.")
        assert fresh.id in self._ids(store, "lunar telemetry archive rotates credentials")

    def test_update_invalidates_the_cached_matrix(self, store: MemoryStore) -> None:
        record = store.add("Deploys run on the legacy staging cluster.")
        store.vector_search(query_text="deploys staging cluster", limit=5)
        updated = store.update(record.id, "Deploys run on the new Oslo staging cluster.")
        assert updated is not None
        hits = store.vector_search(query_text="Oslo staging cluster", limit=5)
        assert hits and hits[0][0].text.startswith("Deploys run on the new Oslo")

    def test_delete_invalidates_the_cached_matrix(self, store: MemoryStore) -> None:
        keep = store.add("The indexer uses a FTS5 keyword table.")
        doomed = store.add("The indexer uses a giant in-memory hash map.")
        assert doomed.id in self._ids(store, "indexer in-memory hash map")
        assert store.delete(doomed.id) is True
        assert doomed.id not in self._ids(store, "indexer in-memory hash map")
        assert keep.id in self._ids(store, "FTS5 keyword table")

    def test_supersede_invalidates_the_cached_matrix(self, store: MemoryStore) -> None:
        old = store.add("We store session tokens in MySQL.")
        store.vector_search(query_text="session tokens", limit=5)
        replacement, superseded = store.replace([old.id], "We store session tokens in Postgres.")
        assert superseded == [old.id]
        assert old.id not in self._ids(store, "where do session tokens live")
        assert replacement.id in self._ids(store, "where do session tokens live")

    def test_import_invalidates_the_cached_matrix(self, store: MemoryStore) -> None:
        store.add("The scheduler uses cron syntax.")
        store.vector_search(query_text="scheduler cron", limit=5)
        source = MemoryStore(":memory:", HashingEmbedder(dim=EMBEDDER_DIM))
        imported = source.add("The vector cache is rebuilt after an import.")
        records = list(source.export_records(namespace=DEFAULT_NAMESPACE, include_embeddings=True))
        assert store.import_records(records)["memories"] == 1
        assert imported.id in self._ids(store, "vector cache rebuilt after import")

    def test_cache_is_per_namespace(self, store: MemoryStore) -> None:
        alpha = store.add("Alpha radar sweeps the northern corridor.", namespace="alpha")
        beta = store.add("Beta radar sweeps the southern corridor.", namespace="beta")
        alpha_ids = self._ids(store, "radar sweeps northern corridor", namespace="alpha")
        beta_ids = self._ids(store, "radar sweeps southern corridor", namespace="beta")
        assert alpha_ids == {alpha.id}
        assert beta_ids == {beta.id}
        assert set(store._vector_cache) == {"alpha", "beta"}

    def test_legacy_json_embeddings_still_load(self, tmp_path: Path) -> None:
        embedder = HashingEmbedder(dim=EMBEDDER_DIM)
        path = tmp_path / "legacy.db"
        store = MemoryStore(str(path), embedder)
        record = store.add("Legacy rows store their embedding as JSON.")
        vector = embedder.embed([record.text])[0]
        with store._lock:
            store._conn.execute(
                "UPDATE memories SET embedding = ? WHERE id = ?",
                (json.dumps(vector).encode("utf-8"), record.id),
            )
            store._conn.commit()
        store.invalidate_vector_cache()
        reloaded = MemoryStore(str(path), embedder)
        hits = reloaded.vector_search(query_text="legacy embedding JSON", limit=3)
        assert hits and hits[0][0].id == record.id
        assert len(hits[0][0].embedding or []) == EMBEDDER_DIM

    def test_pure_python_fallback_matches_numpy_scores(self, store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
        store.add("Fallback scoring walks the cached vectors.")
        store.add("Unrelated facts mention the saxophone archive.")
        query = store.embedder.embed(["fallback scoring cached vectors"])[0]
        with_numpy = store.vector_search(query_embedding=query, limit=5)
        store.invalidate_vector_cache()
        monkeypatch.setattr("src.store._np", None)
        without_numpy = store.vector_search(query_embedding=query, limit=5)
        assert [record.id for record, _ in with_numpy] == [record.id for record, _ in without_numpy]
        for (_, left), (_, right) in zip(with_numpy, without_numpy, strict=True):
            assert left == pytest.approx(right, abs=1e-4)


# ------------------------------------------------------------------ usability
class TestUsabilitySurface:
    """Landing page, error envelopes, body caps and the zero-config CLI."""

    @pytest.fixture()
    def ui_client(self, bot: UnifiedMemoryBot) -> Iterator[TestClient]:
        with TestClient(create_app(bot)) as test_client:
            yield test_client

    def test_landing_page_is_self_contained(self, ui_client: TestClient) -> None:
        response = ui_client.get("/")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        body = response.text
        assert __version__ in body
        assert "/docs" in body
        # A CDN-hosted script or font would render blank behind a firewall.
        assert "https://" not in body
        assert "<script src=" not in body

    def test_unhandled_error_is_json_and_carries_the_request_id(
        self, bot: UnifiedMemoryBot
    ) -> None:
        application = create_app(bot)

        @application.get("/_probe/boom")
        def boom() -> None:
            raise RuntimeError("kaboom-secret-detail")

        with TestClient(application, raise_server_exceptions=False) as client:
            response = client.get("/_probe/boom", headers={"x-request-id": "trace-123"})
        assert response.status_code == 500
        payload = response.json()
        assert payload["error"]["code"] == "internal_error"
        assert payload["error"]["details"]["request_id"] == "trace-123"
        assert response.headers["x-request-id"] == "trace-123"
        assert "kaboom-secret-detail" not in response.text

    def test_oversized_body_is_413_json(
        self, ui_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("UMEMB_MAX_IMPORT_BODY_BYTES", "1024")
        body = '{"memories": ["' + "x" * 4096 + '"]}'
        response = ui_client.post(
            "/memories/import",
            content=body,
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "payload_too_large"

    def test_bad_body_limit_env_fails_loudly(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("UMEMB_MAX_IMPORT_BODY_BYTES", "0")
        with pytest.raises(ValueError, match="greater than zero"):
            _ = _body_limit("UMEMB_MAX_IMPORT_BODY_BYTES", 1024)

    def test_legacy_null_embedding_heals_on_update(
        self, store: MemoryStore
    ) -> None:
        record = store.add("Legacy row without an embedding vector.")
        with store._lock:
            store._conn.execute(
                "UPDATE memories SET embedding = NULL WHERE id = ?", (record.id,)
            )
            store._conn.commit()
        store.invalidate_vector_cache()
        # A NULL vector must not break search for the other rows...
        store.add("Fresh row with a proper embedding vector.")
        hits = store.vector_search(query_text="embedding vector", limit=5)
        assert all(hitted.id != record.id for hitted, _ in hits)
        # ...and updating the legacy row re-embeds it.
        updated = store.update(record.id, text="Legacy row now has an embedding.")
        assert updated is not None
        assert updated.embedding
        query = store.embedder.embed(["legacy row embedding"])[0]
        refreshed = store.vector_search(query_embedding=query, limit=5)
        assert refreshed and refreshed[0][0].id == record.id

    def test_cli_roundtrip(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        db = str(tmp_path / "cli.db")
        text = "User deploys the billing api on Fly.io in the eu-central region."

        assert cli.main(["add", text, "--db", db, "--json"]) == 0
        added = json.loads(capsys.readouterr().out)
        memory_id = added["memory"]["id"]

        assert cli.main(["search", "Fly.io billing", "--db", db, "--json"]) == 0
        hits = json.loads(capsys.readouterr().out)
        assert hits and hits[0]["id"] == memory_id

        assert cli.main(["list", "--db", db, "--json"]) == 0
        assert [row["id"] for row in json.loads(capsys.readouterr().out)] == [memory_id]

        assert cli.main(["get", memory_id, "--db", db]) == 0
        assert json.loads(capsys.readouterr().out)["text"] == text

        backup = tmp_path / "backup.jsonl"
        assert cli.main(["export", "--out", str(backup), "--db", db]) == 0
        record = json.loads(backup.read_text(encoding="utf-8").strip())
        assert record["id"] == memory_id

        assert cli.main(["delete", memory_id, "--db", db]) == 0
        capsys.readouterr()
        assert cli.main(["get", memory_id, "--db", db]) == 1
        assert "not found" in capsys.readouterr().err

        assert cli.main(["version"]) == 0
        assert __version__ in capsys.readouterr().out

    def test_cli_health_and_import_roundtrip(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        source = str(tmp_path / "source.db")
        target = str(tmp_path / "target.db")
        assert cli.main(["add", "User keeps backups in object storage.", "--db", source]) == 0
        capsys.readouterr()
        backup = tmp_path / "export.jsonl"
        assert cli.main(["export", "--out", str(backup), "--db", source]) == 0

        assert cli.main(["import", str(backup), "--db", target]) == 0
        assert "Imported 1 memories" in capsys.readouterr().out
        assert cli.main(["list", "--db", target, "--json"]) == 0
        assert "object storage" in capsys.readouterr().out

        assert cli.main(["health", "--db", target]) == 0
        assert json.loads(capsys.readouterr().out)["memories"] >= 1

    @pytest.mark.parametrize("client", ["claude", "cursor", "generic"])
    def test_cli_setup_prints_usable_mcp_config(
        self, client: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert cli.main(["setup", "--client", client]) == 0
        printed = capsys.readouterr().out
        blocks: list[dict] = []
        buffer: list[str] = []
        for line in printed.splitlines():
            if line.startswith("{"):
                buffer = [line]
            elif buffer:
                buffer.append(line)
                if line.startswith("}"):
                    blocks.append(json.loads("\n".join(buffer)))
                    buffer = []
        assert blocks, f"{client} printed no JSON config"
        assert all("mcpServers" in block for block in blocks)
        server = blocks[0]["mcpServers"]["unified-memory-bot"]
        assert server["command"] == "umemb"
        assert server["args"] == ["mcp"]


class TestWritePathSpeedups:
    """The speed pass must not change behaviour under scale or caching."""

    def test_conflict_beyond_a_newest_window_is_still_found(
        self, store: MemoryStore, resolver: ConflictResolver
    ) -> None:
        """An old contradicting memory is resolved, not missed with the corpus size."""
        old, _ = resolver.apply(
            ExtractedFact(text="The billing service stores its exports in MySQL."),
            namespace="scale",
        )
        for index in range(1300):
            store.add(
                f"Unrelated operational note {index} about the {index} queue worker.",
                namespace="scale",
            )
        assert store.get(old.result_id, namespace="scale") is not None

        resolution, record = resolver.apply(
            ExtractedFact(text="We migrated to Postgres for the billing service exports."),
            namespace="scale",
        )
        assert resolution.action is Action.DELETE
        assert old.result_id in resolution.removed_ids
        assert store.get(old.result_id, namespace="scale") is None
        assert record is not None and "Postgres" in record.text

    def test_vector_index_follows_appends_and_invalidates_on_delete(
        self, store: MemoryStore
    ) -> None:
        """A search after an add sees it; a delete is never served from cache."""
        first = store.add("The alpha report ships from the nightly job.", namespace="alpha")
        hits = store.vector_search(
            query_text="alpha report nightly job", limit=5, namespace="alpha"
        )
        assert {record.id for record, _score in hits} == {first.id}
        cached = store._vector_cache["alpha"]

        second = store.add("The beta report ships from the hourly job.", namespace="alpha")
        assert store._vector_cache["alpha"] is cached
        hits = store.vector_search(query_text="beta report hourly job", limit=5, namespace="alpha")
        assert second.id in {record.id for record, _score in hits}

        store.delete(second.id, namespace="alpha")
        hits = store.vector_search(query_text="beta report hourly job", limit=5, namespace="alpha")
        assert second.id not in {record.id for record, _score in hits}

    def test_query_embedding_cache_survives_writes(self, store: MemoryStore) -> None:
        """Repeated queries reuse one embedding; a new fact does not evict it."""
        store.add("Retention for the audit log is ninety days.", namespace="cache")
        first = store.embed_query("how long is audit log retention")
        store.add("Retention for the trace log is thirty days.", namespace="cache")
        assert store.embed_query("how long is audit log retention") is first


class TestFlagshipUiAndCli:
    def test_ui_and_dashboard_endpoints(self, tmp_path: Path) -> None:
        from src.server import UnifiedMemoryBot, create_app

        bot = UnifiedMemoryBot(
            db_path=str(tmp_path / "ui.db"),
            extractor=FactExtractor(mode="mock"),
        )
        with TestClient(create_app(bot)) as client:
            for path in ("/ui", "/dashboard"):
                resp = client.get(path)
                assert resp.status_code == 200
                assert "text/html" in resp.headers.get("content-type", "")
                assert __version__ in resp.text
                assert "Hybrid Search Playground" in resp.text
                assert "https://" not in resp.text
                assert "<script src=" not in resp.text

    def test_stats_requires_auth_when_api_key_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.server import UnifiedMemoryBot, create_app

        monkeypatch.setenv("UMEMB_API_KEY", "secret-test-key")
        bot = UnifiedMemoryBot(
            db_path=str(tmp_path / "auth.db"),
            extractor=FactExtractor(mode="mock"),
        )
        bot.add_memory("User deploys services with Docker Compose.", namespace="ops")
        with TestClient(create_app(bot)) as client:
            assert client.get("/ui").status_code == 200
            assert client.get("/stats").status_code == 401
            authed = client.get(
                "/stats", headers={"Authorization": "Bearer secret-test-key"}
            )
            assert authed.status_code == 200
            data = authed.json()
            assert data["active_memories"] >= 1
            assert "ops" in data["namespaces"]
            assert data["fts5"] is True

    def test_cli_status_search_inspect_bench(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from src.server import UnifiedMemoryBot

        monkeypatch.setenv("NO_COLOR", "1")
        db_path = str(tmp_path / "cli.db")
        bot = UnifiedMemoryBot(db_path=db_path, extractor=FactExtractor(mode="mock"))
        added = bot.add_memory("User prefers dark mode in the editor.", namespace="default")
        memory_id = added["memory"]["id"]

        assert cli.main(["status", "--db", db_path]) == 0
        out = capsys.readouterr().out
        assert "Unified Memory Bot Status" in out

        assert cli.main(["status", "--db", db_path, "--json"]) == 0
        status_json = json.loads(capsys.readouterr().out)
        assert status_json["active_memories"] >= 1

        assert cli.main(["search", "dark mode", "--db", db_path]) == 0
        search_out = capsys.readouterr().out
        assert memory_id in search_out

        assert cli.main(["search", "dark mode", "--db", db_path, "--json"]) == 0
        search_json = json.loads(capsys.readouterr().out)
        assert len(search_json) >= 1

        assert cli.main(["inspect", memory_id, "--db", db_path]) == 0
        inspect_out = capsys.readouterr().out
        assert memory_id in inspect_out

        assert cli.main(["inspect", memory_id, "--db", db_path, "--json"]) == 0
        inspect_json = json.loads(capsys.readouterr().out)
        assert inspect_json["memory"]["id"] == memory_id

        assert cli.main(["bench", "--count", "20"]) == 0
        bench_out = capsys.readouterr().out
        assert "Benchmark" in bench_out

        assert cli.main(["bench", "--count", "20", "--json"]) == 0
        bench_json = json.loads(capsys.readouterr().out)
        assert bench_json["count"] == 20

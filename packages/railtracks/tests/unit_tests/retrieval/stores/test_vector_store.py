"""Tests for VectorStore + InMemoryBackend — Phase 1."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import fields, replace
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest
from railtracks.retrieval.stores.models import (
    ALL_SCOPES,
    StoreEntry,
    StoreQuery,
    StoreScope,
    exact_scope_filter,
)
from railtracks.retrieval.stores.protocol import Store
from railtracks.retrieval.stores.vector.backends.in_memory import InMemoryBackend
from railtracks.retrieval.stores.vector.base import (
    _RESERVED_PAYLOAD_KEYS,
    VectorStore,
    _entry_to_payload,
    _payload_to_entry,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_entry(
    user_id: str = "alice",
    content: str = "hello world",
    vector: list[float] | None = None,
) -> StoreEntry:
    if vector is None:
        vector = [1.0, 0.0, 0.0]
    return StoreEntry(
        id=uuid4(),
        content=content,
        vector=vector,
        embedding_model="toy",
        chunk_id=uuid4(),
        document_id=uuid4(),
        scope=StoreScope(labels={"user_id": user_id}),
    )


def _make_query(
    user_id: str = "alice",
    embedding: list[float] | None = None,
    top_k: int = 10,
) -> StoreQuery:
    if embedding is None:
        embedding = [1.0, 0.0, 0.0]
    return StoreQuery(
        text="query",
        scope=StoreScope(labels={"user_id": user_id}),
        embedding=embedding,
        top_k=top_k,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


async def test_vector_store_satisfies_store_protocol():
    store = VectorStore(InMemoryBackend())
    assert isinstance(store, Store)


async def test_write_read_roundtrip():
    store = VectorStore(InMemoryBackend())
    entry = _make_entry()

    result_id = await store.write(entry)
    assert result_id == str(entry.id)

    results = await store.read(_make_query())
    assert len(results) == 1
    assert results[0].entry.id == entry.id


async def test_scope_filter_enforcement():
    store = VectorStore(InMemoryBackend())

    entry_alice = _make_entry(user_id="alice", vector=[1.0, 0.0, 0.0])
    entry_bob = _make_entry(user_id="bob", vector=[1.0, 0.0, 0.0])

    await store.write(entry_alice)
    await store.write(entry_bob)

    results = await store.read(_make_query(user_id="alice"))
    assert len(results) == 1
    assert results[0].entry.id == entry_alice.id

    results = await store.read(_make_query(user_id="bob"))
    assert len(results) == 1
    assert results[0].entry.id == entry_bob.id


def _scoped_entry(labels: dict | None, vector: list[float] | None = None) -> StoreEntry:
    return StoreEntry(
        id=uuid4(),
        content=f"entry {labels}",
        vector=vector or [1.0, 0.0, 0.0],
        embedding_model="toy",
        chunk_id=uuid4(),
        document_id=uuid4(),
        scope=StoreScope(labels=labels) if labels is not None else None,
    )


async def _store_with_mixed_scopes() -> tuple[VectorStore, dict[str, StoreEntry]]:
    store = VectorStore(InMemoryBackend())
    entries = {
        "alice": _scoped_entry({"tenant": "alice"}),
        "alice_prod": _scoped_entry({"tenant": "alice", "env": "prod"}),
        "bob": _scoped_entry({"tenant": "bob"}),
        "unscoped": _scoped_entry(None),
    }
    for entry in entries.values():
        await store.write(entry)
    return store, entries


def test_scope_key_ignores_label_order():
    a = StoreScope(labels={"tenant": "alice", "env": "prod"})
    b = StoreScope(labels={"env": "prod", "tenant": "alice"})
    assert a.to_key() == b.to_key()
    assert a.to_key() != StoreScope(labels={"tenant": "alice"}).to_key()


def test_exact_scope_filter_treats_none_and_empty_scope_as_unscoped():
    assert exact_scope_filter(None) == exact_scope_filter(StoreScope())


def test_payload_records_exact_scope_for_scoped_and_unscoped_entries():
    scoped = _entry_to_payload(_scoped_entry({"tenant": "alice"}))
    unscoped = _entry_to_payload(_scoped_entry(None))

    assert scoped["scope"] == StoreScope(labels={"tenant": "alice"}).to_key()
    assert scoped["scope_tenant"] == "alice"
    assert unscoped["scope"] == StoreScope().to_key()


async def test_read_scope_is_exact_not_subset():
    store, entries = await _store_with_mixed_scopes()

    results = await store.read(
        StoreQuery(
            text="q",
            scope=StoreScope(labels={"tenant": "alice"}),
            embedding=[1.0, 0.0, 0.0],
        )
    )

    assert [r.entry.id for r in results] == [entries["alice"].id]


@pytest.mark.parametrize("scope", [None, StoreScope()])
async def test_read_without_scope_matches_only_unscoped_entries(scope):
    store, entries = await _store_with_mixed_scopes()

    results = await store.read(
        StoreQuery(text="q", scope=scope, embedding=[1.0, 0.0, 0.0])
    )

    assert [r.entry.id for r in results] == [entries["unscoped"].id]


async def test_read_with_all_scopes_searches_every_scope():
    store, entries = await _store_with_mixed_scopes()

    results = await store.read(
        StoreQuery(text="q", scope=ALL_SCOPES, embedding=[1.0, 0.0, 0.0])
    )

    assert {r.entry.id for r in results} == {e.id for e in entries.values()}


async def test_all_scopes_does_not_bypass_metadata_filters():
    store, entries = await _store_with_mixed_scopes()

    results = await store.read(
        StoreQuery(
            text="q",
            scope=ALL_SCOPES,
            embedding=[1.0, 0.0, 0.0],
            metadata_filters={"scope_tenant": "bob"},
        )
    )

    assert [r.entry.id for r in results] == [entries["bob"].id]


async def test_clear_rejects_all_scopes():
    store, entries = await _store_with_mixed_scopes()

    with pytest.raises(ValueError, match="ALL_SCOPES"):
        await store.clear(ALL_SCOPES)  # type: ignore[arg-type]

    assert len(await store.find({}, limit=10)) == len(entries)


@pytest.mark.parametrize(
    "metadata_filters",
    [
        {"scope_tenant": "alice"},
        {"scope": StoreScope(labels={"tenant": "alice"}).to_key()},
    ],
)
async def test_metadata_filters_cannot_override_scope(metadata_filters):
    store, entries = await _store_with_mixed_scopes()

    results = await store.read(
        StoreQuery(
            text="q",
            scope=StoreScope(labels={"tenant": "bob"}),
            embedding=[1.0, 0.0, 0.0],
            metadata_filters=metadata_filters,
        )
    )

    assert entries["alice"].id not in {r.entry.id for r in results}


async def test_read_does_not_mutate_metadata_filters():
    store, _ = await _store_with_mixed_scopes()
    metadata_filters = {"page": 1}

    await store.read(
        StoreQuery(
            text="q",
            scope=StoreScope(labels={"tenant": "bob"}),
            embedding=[1.0, 0.0, 0.0],
            metadata_filters=metadata_filters,
        )
    )

    assert metadata_filters == {"page": 1}


async def test_clear_removes_only_the_exact_scope():
    store, entries = await _store_with_mixed_scopes()

    await store.clear(StoreScope(labels={"tenant": "alice"}))

    remaining = {e.id for e in await store.find({}, limit=10)}
    assert remaining == {
        entries["alice_prod"].id,
        entries["bob"].id,
        entries["unscoped"].id,
    }


async def test_clear_with_empty_scope_removes_only_unscoped_entries():
    store, entries = await _store_with_mixed_scopes()

    await store.clear(StoreScope())

    remaining = {e.id for e in await store.find({}, limit=10)}
    assert entries["unscoped"].id not in remaining
    assert len(remaining) == 3


async def test_read_returns_full_entry():
    """Read returns the entry with its content intact —
    no projection layer between backend and caller."""
    store = VectorStore(InMemoryBackend())
    entry = _make_entry(content="full content")
    await store.write(entry)

    results = await store.read(_make_query())
    assert len(results) == 1
    assert results[0].entry.content == "full content"


async def test_delete():
    store = VectorStore(InMemoryBackend())
    entry = _make_entry()
    entry_id = await store.write(entry)

    await store.delete(entry_id)

    results = await store.read(_make_query())
    assert results == []


async def test_clear_scope():
    store = VectorStore(InMemoryBackend())

    scope_a = StoreScope(labels={"user_id": "alice"})

    entry_a1 = _make_entry(user_id="alice", vector=[1.0, 0.0, 0.0])
    entry_a2 = _make_entry(user_id="alice", vector=[0.0, 1.0, 0.0])
    entry_b = _make_entry(user_id="bob", vector=[1.0, 0.0, 0.0])

    await store.write(entry_a1)
    await store.write(entry_a2)
    await store.write(entry_b)

    await store.clear(scope_a)

    results_a = await store.read(_make_query(user_id="alice"))
    assert results_a == []

    results_b = await store.read(_make_query(user_id="bob"))
    assert len(results_b) == 1
    assert results_b[0].entry.id == entry_b.id


async def test_count_empty_store():
    store = VectorStore(InMemoryBackend())
    assert await store.count() == 0
    assert await store.count({"scope_user_id": "alice"}) == 0


async def test_count_all_entries():
    store = VectorStore(InMemoryBackend())
    await store.write(_make_entry(user_id="alice"))
    await store.write(_make_entry(user_id="alice"))
    await store.write(_make_entry(user_id="bob"))

    assert await store.count() == 3
    assert await store.count(None) == 3
    assert await store.count({}) == 3


async def test_count_with_filters():
    store = VectorStore(InMemoryBackend())
    await store.write(_make_entry(user_id="alice"))
    await store.write(_make_entry(user_id="alice"))
    await store.write(_make_entry(user_id="bob"))

    assert await store.count({"scope_user_id": "alice"}) == 2
    assert await store.count({"scope_user_id": "bob"}) == 1
    assert await store.count({"scope_user_id": "carol"}) == 0


async def test_search_drops_nonfinite_vectors_without_warnings(caplog):
    """Pathological stored vectors (NaN / inf) must not produce numpy
    warnings, must not appear in results, must not poison the rank
    ordering of valid neighbors, and must be logged so users can spot
    the bad data in their store."""
    import logging
    import warnings

    store = VectorStore(InMemoryBackend())

    good = _make_entry(user_id="alice", vector=[1.0, 0.0, 0.0])
    nan_vec = _make_entry(user_id="alice", vector=[float("nan"), 0.0, 0.0])
    inf_vec = _make_entry(user_id="alice", vector=[float("inf"), 0.0, 0.0])

    await store.write(good)
    await store.write(nan_vec)
    await store.write(inf_vec)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with caplog.at_level(logging.WARNING):
            results = await store.read(_make_query(user_id="alice"))

    ids = {r.entry.id for r in results}
    assert good.id in ids
    assert nan_vec.id not in ids
    assert inf_vec.id not in ids

    # Confirm the bad vectors got logged (count and ids visible to caller).
    warnings_for_bad_vectors = [
        rec for rec in caplog.records if "non-finite" in rec.getMessage()
    ]
    assert len(warnings_for_bad_vectors) == 1
    msg = warnings_for_bad_vectors[0].getMessage()
    assert "2 candidate" in msg
    assert str(nan_vec.id) in msg or str(inf_vec.id) in msg


async def test_read_rank_order():
    store = VectorStore(InMemoryBackend())

    e1 = _make_entry(vector=[1.0, 0.0, 0.0])
    e2 = _make_entry(vector=[0.9, 0.1, 0.0])
    e3 = _make_entry(vector=[0.0, 1.0, 0.0])

    await store.write(e1)
    await store.write(e2)
    await store.write(e3)

    results = await store.read(
        StoreQuery(
            embedding=[1.0, 0.0, 0.0],
            top_k=3,
            scope=StoreScope(labels={"user_id": "alice"}),
        )
    )
    assert len(results) == 3
    assert results[0].rank == 0
    assert results[1].rank == 1
    assert results[2].rank == 2
    assert results[0].score >= results[1].score >= results[2].score


async def test_cosine_ranking_correctness():
    store = VectorStore(InMemoryBackend())

    near = _make_entry(user_id="alice", vector=[0.9, 0.1, 0.0])
    orthogonal = _make_entry(user_id="alice", vector=[0.0, 0.0, 1.0])

    await store.write(near)
    await store.write(orthogonal)

    results = await store.read(_make_query(user_id="alice", embedding=[1.0, 0.0, 0.0]))
    assert len(results) == 2
    assert results[0].rank == 0
    assert results[0].entry.id == near.id


async def test_chunk_roundtrip_preserves_all_fields():
    store = VectorStore(InMemoryBackend())

    document_id = uuid4()
    chunk_id = uuid4()
    parent_chunk_id = uuid4()
    entry = StoreEntry(
        id=uuid4(),
        content="full content",
        vector=[1.0, 0.0, 0.0],
        embedding_model="toy",
        embedding_version="v1",
        chunk_id=chunk_id,
        document_id=document_id,
        chunk_index=7,
        parent_chunk_id=parent_chunk_id,
        chunk_offsets=(12, 48),
        chunk_metadata={"section": "intro", "lang": "en"},
        scope=StoreScope(labels={"user_id": "alice"}),
    )

    await store.write(entry)
    results = await store.read(_make_query())

    assert len(results) == 1
    got = results[0].entry
    assert got.chunk_id == chunk_id
    assert got.document_id == document_id
    assert got.chunk_index == 7
    assert got.parent_chunk_id == parent_chunk_id
    assert got.chunk_offsets == (12, 48)
    assert got.chunk_metadata == {"section": "intro", "lang": "en"}
    assert got.embedding_version == "v1"


async def test_read_raises_without_embedding():
    store = VectorStore(InMemoryBackend())
    query = StoreQuery(
        text="hello",
        scope=StoreScope(labels={"user_id": "alice"}),
        embedding=None,
    )
    with pytest.raises(ValueError, match="query.embedding"):
        await store.read(query)


async def test_snapshot_persists_across_instances(tmp_path: Path):
    path = tmp_path / "store.json"

    store_a = VectorStore(InMemoryBackend(snapshot_path=path))
    entry = _make_entry()
    await store_a.write(entry)

    assert path.exists()

    store_b = VectorStore(InMemoryBackend(snapshot_path=path))
    results = await store_b.read(_make_query())
    assert len(results) == 1
    assert results[0].entry.id == entry.id


async def test_snapshot_keeps_non_ascii_text_readable(tmp_path: Path):
    path = tmp_path / "store.json"

    await VectorStore(InMemoryBackend(snapshot_path=path)).write(
        _make_entry(content="你好 😀")
    )

    assert "你好 😀".encode("utf-8") in path.read_bytes()
    reloaded = VectorStore(InMemoryBackend(snapshot_path=path))
    results = await reloaded.read(_make_query())
    assert results[0].entry.content == "你好 😀"


async def test_snapshot_reflects_deletes(tmp_path: Path):
    path = tmp_path / "store.json"

    store = VectorStore(InMemoryBackend(snapshot_path=path))
    entry = _make_entry()
    await store.write(entry)
    await store.delete(str(entry.id))

    reloaded = VectorStore(InMemoryBackend(snapshot_path=path))
    results = await reloaded.read(_make_query())
    assert results == []


async def test_snapshot_no_path_leaves_no_file(tmp_path: Path):
    store = VectorStore(InMemoryBackend())
    await store.write(_make_entry())
    assert list(tmp_path.iterdir()) == []


async def test_pgvector_import_error():
    from railtracks.retrieval.stores.vector.backends.pgvector import PgvectorBackend

    backend = PgvectorBackend(dsn="postgresql://localhost/test")

    import builtins

    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name == "asyncpg":
            raise ImportError("no module named asyncpg")
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=mock_import):
        with pytest.raises(ImportError, match="railtracks\\[stores-vector\\]"):
            await backend.initialize()


# ---------------------------------------------------------------------------
# chunk_metadata payload encoding — scalars are not stored twice
# ---------------------------------------------------------------------------


def _metadata_entry(chunk_metadata: dict) -> StoreEntry:
    return replace(_make_entry(), chunk_metadata=chunk_metadata)


def test_payload_spreads_prefixed_scalars_and_blobs_only_non_scalars():
    entry = _metadata_entry({"page": 3, "lang": "en", "tags": ["a", "b"]})

    payload = _entry_to_payload(entry)

    assert payload["meta_page"] == 3
    assert payload["meta_lang"] == "en"
    assert "page" not in payload
    assert "meta_tags" not in payload
    assert json.loads(payload["chunk_metadata"]) == {"tags": ["a", "b"]}
    assert json.loads(payload["chunk_meta_keys"]) == ["page", "lang"]


def test_payload_with_only_scalars_has_no_blob():
    payload = _entry_to_payload(_metadata_entry({"page": 3}))

    assert "chunk_metadata" not in payload


@pytest.mark.parametrize(
    "chunk_metadata",
    [
        {"page": 3, "lang": "en", "flag": False, "none": None},
        {"tags": ["a"], "nested": {"x": 1}},
        {"page": 3, "tags": ["a"]},
        {},
    ],
)
def test_chunk_metadata_round_trips(chunk_metadata):
    entry = _metadata_entry(chunk_metadata)

    got = _payload_to_entry(str(entry.id), _entry_to_payload(entry))

    assert got.chunk_metadata == chunk_metadata


def test_none_scalar_round_trips_when_backend_drops_the_key():
    entry = _metadata_entry({"page": None, "lang": "en"})
    payload = _entry_to_payload(entry)
    del payload["meta_page"]  # Chroma drops None-valued metadata keys

    got = _payload_to_entry(str(entry.id), payload)

    assert got.chunk_metadata == {"page": None, "lang": "en"}


def test_payload_with_non_label_scope_value_still_decodes():
    # Before #1746, metadata like {"scope_x": None} was spread as a top-level
    # key; it must not make the read fail now that StoreScope checks labels.
    entry = _scoped_entry({"tenant": "alice"})
    payload = _entry_to_payload(entry)
    payload["scope_x"] = None

    got = _payload_to_entry(str(entry.id), payload)

    assert got.scope == StoreScope(labels={"tenant": "alice"})


def test_legacy_payload_with_full_blob_still_decodes():
    entry = _metadata_entry({})
    payload = _entry_to_payload(entry)
    payload["chunk_metadata"] = json.dumps({"page": 3, "tags": ["a"]})
    payload["page"] = 3

    got = _payload_to_entry(str(entry.id), payload)

    assert got.chunk_metadata == {"page": 3, "tags": ["a"]}


@pytest.mark.parametrize(
    "key",
    [
        "summary",
        "content",
        "document_id",
        "scope",
        "chunk_meta_keys",
        "scope_user_id",
        "keys",
    ],
)
def test_chunk_metadata_key_colliding_with_entry_field_round_trips(key):
    entry = _metadata_entry({key: "from-metadata", "page": 3})

    payload = _entry_to_payload(entry)
    got = _payload_to_entry(str(entry.id), payload)

    assert got.chunk_metadata == {key: "from-metadata", "page": 3}
    assert payload[f"meta_{key}"] == "from-metadata"
    assert payload.get(key) != "from-metadata"
    assert got.content == entry.content
    assert got.document_id == entry.document_id
    assert got.scope == entry.scope


# ---------------------------------------------------------------------------
# Filter keys are translated to the prefixed metadata keys
# ---------------------------------------------------------------------------


def _csv_like_entry(scope: StoreScope | None, metadata: dict) -> StoreEntry:
    return StoreEntry(
        id=uuid4(),
        content="row",
        vector=[1.0, 0.0, 0.0],
        embedding_model="toy",
        chunk_id=uuid4(),
        document_id=uuid4(),
        scope=scope,
        chunk_metadata=metadata,
    )


async def test_metadata_filter_on_reserved_name_matches_the_metadata_value():
    # A CSV column named document_id is filterable and doesn't hit the
    # internal document id.
    store = VectorStore(InMemoryBackend())
    row = _csv_like_entry(None, {"document_id": "42"})
    other = _csv_like_entry(None, {"document_id": "7"})
    await store.write(row)
    await store.write(other)

    results = await store.read(
        StoreQuery(
            text="q",
            embedding=[1.0, 0.0, 0.0],
            metadata_filters={"document_id": "42"},
        )
    )
    by_internal_id = await store.read(
        StoreQuery(
            text="q",
            embedding=[1.0, 0.0, 0.0],
            metadata_filters={"document_id": str(row.document_id)},
        )
    )

    assert [r.entry.id for r in results] == [row.id]
    assert by_internal_id == []


async def test_planted_scope_label_in_metadata_does_not_enter_a_scope():
    store = VectorStore(InMemoryBackend())
    alice = StoreScope(labels={"tenant": "alice"})
    real = _csv_like_entry(alice, {})
    planted = _csv_like_entry(None, {"scope_tenant": "alice", "scope": alice.to_key()})
    await store.write(real)
    await store.write(planted)

    results = await store.read(
        StoreQuery(text="q", scope=alice, embedding=[1.0, 0.0, 0.0])
    )

    assert [r.entry.id for r in results] == [real.id]


async def test_find_count_and_delete_where_translate_metadata_keys():
    store = VectorStore(InMemoryBackend())
    entry = _csv_like_entry(None, {"page": 4})
    await store.write(entry)
    await store.write(_csv_like_entry(None, {"page": 5}))

    [found] = await store.find({"page": 4, "document_id": str(entry.document_id)})
    assert found.id == entry.id
    assert await store.count({"page": 4}) == 1

    await store.delete_where({"page": 4})

    assert await store.count({"page": 4}) == 0
    assert await store.count() == 1


# ---------------------------------------------------------------------------
# _RESERVED_PAYLOAD_KEYS stays in sync with StoreEntry and the payload
# ---------------------------------------------------------------------------

# StoreEntry fields that are never written as a top-level payload key of their
# own: the id is the backend's row id, the backend owns the vector, and scope
# is spread as scope_* keys.
_UNWRITTEN_ENTRY_FIELDS = {"id", "vector"}


def _fully_populated_entry() -> StoreEntry:
    chunk_id = uuid4()
    return StoreEntry(
        id=uuid4(),
        content="text",
        vector=[1.0, 0.0, 0.0],
        embedding_model="toy",
        embedding_version="v1",
        chunk_id=chunk_id,
        document_id=uuid4(),
        chunk_index=2,
        parent_chunk_id=uuid4(),
        chunk_offsets=(0, 4),
        chunk_metadata={"page": 3, "tags": ["a"]},
        scope=StoreScope(labels={"user_id": "alice"}),
    )


def test_reserved_payload_keys_cover_every_store_entry_field():
    # Adding a StoreEntry field fails here until it is either reserved or
    # listed in _UNWRITTEN_ENTRY_FIELDS.
    entry_fields = {f.name for f in fields(StoreEntry)}
    assert _UNWRITTEN_ENTRY_FIELDS <= entry_fields
    assert _RESERVED_PAYLOAD_KEYS == (entry_fields - _UNWRITTEN_ENTRY_FIELDS) | {
        "chunk_meta_keys"
    }


def test_payload_writes_exactly_the_reserved_keys():
    # A fully populated entry writes every reserved key and nothing else,
    # apart from scope_* labels and the meta_* chunk_metadata scalars.
    entry = _fully_populated_entry()

    payload = _entry_to_payload(entry)

    written = {k for k in payload if not k.startswith(("scope_", "meta_"))}
    assert written == _RESERVED_PAYLOAD_KEYS


# Built from StoreEntry rather than _RESERVED_PAYLOAD_KEYS, so a key dropped
# from that list still gets a case here.
_ENTRY_FIELD_KEYS = sorted(
    {f.name for f in fields(StoreEntry)} - _UNWRITTEN_ENTRY_FIELDS
    | {"chunk_meta_keys", "scope_x"}
)


@pytest.mark.parametrize("key", _ENTRY_FIELD_KEYS)
def test_reserved_key_in_metadata_round_trips_when_fields_are_unset(key):
    # Optional fields left unset still keep their names out of the spread, so
    # metadata can't fill an unset field or break its decoding on read.
    entry = StoreEntry(
        id=uuid4(),
        content="text",
        vector=[1.0, 0.0, 0.0],
        embedding_model="toy",
        chunk_id=uuid4(),
        document_id=uuid4(),
        chunk_metadata={key: "from-metadata"},
    )

    got = _payload_to_entry(str(entry.id), _entry_to_payload(entry))

    assert got.chunk_metadata == {key: "from-metadata"}
    assert got.content == entry.content
    for name in (
        "parent_chunk_id",
        "chunk_offsets",
        "embedding_version",
    ):
        assert getattr(got, name) is None, name
    assert not got.scope.labels


# ---------------------------------------------------------------------------
# Payloads from older versions
# ---------------------------------------------------------------------------

# Written by versions that still had these StoreEntry fields.
_LEGACY_ENRICHMENT_PAYLOAD = {
    "abstract": "abs",
    "summary": "sum",
    "valid_from": "2026-01-01T00:00:00+00:00",
    "valid_until": "2026-12-31T00:00:00+00:00",
    "entities": json.dumps(
        [{"name": "n", "type": "t", "source_chunk_id": str(uuid4()), "metadata": {}}]
    ),
}


def test_payload_with_removed_enrichment_keys_still_decodes():
    entry = _metadata_entry({"page": 3})
    payload = {**_entry_to_payload(entry), **_LEGACY_ENRICHMENT_PAYLOAD}

    got = _payload_to_entry(str(entry.id), payload)

    assert got.chunk_metadata == {"page": 3}
    assert got.content == entry.content
    assert got.scope == entry.scope
    for name in _LEGACY_ENRICHMENT_PAYLOAD:
        assert not hasattr(got, name), name


async def test_legacy_enrichment_keys_do_not_leak_through_a_store_read():
    backend = InMemoryBackend()
    store = VectorStore(backend)
    entry = _metadata_entry({"page": 3})
    await backend.upsert(
        str(entry.id),
        entry.vector,
        {**_entry_to_payload(entry), **_LEGACY_ENRICHMENT_PAYLOAD},
    )

    [hit] = await store.read(_make_query())
    [found] = await store.find({}, limit=1)

    assert hit.entry.chunk_metadata == {"page": 3}
    assert found.chunk_metadata == {"page": 3}


def test_payload_no_longer_writes_removed_enrichment_keys():
    payload = _entry_to_payload(_fully_populated_entry())

    assert not set(_LEGACY_ENRICHMENT_PAYLOAD) & set(payload)


# ---------------------------------------------------------------------------
# metadata_filters on find / count / delete_where
# ---------------------------------------------------------------------------


async def test_find_count_and_delete_where_accept_metadata_filters():
    store = VectorStore(InMemoryBackend())
    entry = _csv_like_entry(None, {"page": 4})
    await store.write(entry)
    await store.write(_csv_like_entry(None, {"page": 5}))

    [found] = await store.find(metadata_filters={"page": 4})
    assert found.id == entry.id
    assert await store.count(metadata_filters={"page": 4}) == 1

    await store.delete_where(metadata_filters={"page": 4})

    assert await store.count(metadata_filters={"page": 4}) == 0
    assert await store.count() == 1


async def test_metadata_filters_on_store_methods_always_mean_chunk_metadata():
    # document_id is an entry field in filters, but chunk metadata here.
    store = VectorStore(InMemoryBackend())
    row = _csv_like_entry(None, {"document_id": "42"})
    await store.write(row)
    await store.write(_csv_like_entry(None, {"document_id": "7"}))

    [found] = await store.find(metadata_filters={"document_id": "42"}, limit=10)
    assert found.id == row.id
    by_internal_id = await store.find(
        metadata_filters={"document_id": str(row.document_id)}
    )
    assert by_internal_id == []
    assert await store.count(metadata_filters={"document_id": "42"}) == 1

    await store.delete_where(metadata_filters={"document_id": "42"})

    assert await store.count() == 1
    assert await store.count({"document_id": str(row.document_id)}) == 0


async def test_filters_and_metadata_filters_combine():
    store = VectorStore(InMemoryBackend())
    alice = StoreScope(labels={"tenant": "alice"})
    alice_page = _csv_like_entry(alice, {"page": 4})
    bob_page = _csv_like_entry(StoreScope(labels={"tenant": "bob"}), {"page": 4})
    alice_other = _csv_like_entry(alice, {"page": 5})
    for entry in (alice_page, bob_page, alice_other):
        await store.write(entry)

    scope_filter = exact_scope_filter(alice)
    found = await store.find(scope_filter, limit=10, metadata_filters={"page": 4})
    assert [e.id for e in found] == [alice_page.id]
    assert await store.count(scope_filter, metadata_filters={"page": 4}) == 1

    await store.delete_where(scope_filter, metadata_filters={"page": 4})

    remaining = {e.id for e in await store.find({}, limit=10)}
    assert remaining == {bob_page.id, alice_other.id}


_STORE_FILTER_METHODS = pytest.mark.parametrize(
    "method", ["find", "count", "delete_where"]
)


@_STORE_FILTER_METHODS
async def test_conflicting_filters_and_metadata_filters_raise(method):
    store = VectorStore(InMemoryBackend())
    await store.write(_csv_like_entry(None, {"page": 4}))

    with pytest.raises(ValueError, match="page"):
        await getattr(store, method)({"page": 4}, metadata_filters={"page": 5})

    assert await store.count() == 1


@_STORE_FILTER_METHODS
async def test_filters_equal_only_across_types_raise(method):
    # 1 == True in Python, but pgvector compares JSONB, where they differ.
    store = VectorStore(InMemoryBackend())
    await store.write(_csv_like_entry(None, {"flag": 1}))

    with pytest.raises(ValueError, match="flag"):
        await getattr(store, method)({"flag": 1}, metadata_filters={"flag": True})

    assert await store.count() == 1


@_STORE_FILTER_METHODS
async def test_agreeing_filters_and_metadata_filters_are_accepted(method):
    store = VectorStore(InMemoryBackend())
    await store.write(_csv_like_entry(None, {"page": 4}))

    await getattr(store, method)({"page": 4}, metadata_filters={"page": 4})


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"filters": {}},
        {"metadata_filters": {}},
        {"filters": {}, "metadata_filters": {}},
    ],
)
async def test_delete_where_rejects_empty_filters(kwargs):
    store = VectorStore(InMemoryBackend())
    await store.write(_make_entry())

    with pytest.raises(ValueError, match="clear"):
        await store.delete_where(**kwargs)

    assert await store.count() == 1


async def test_clear_of_unscoped_namespace_still_works():
    store = VectorStore(InMemoryBackend())
    unscoped = _csv_like_entry(None, {})
    scoped = _csv_like_entry(StoreScope(labels={"tenant": "alice"}), {})
    await store.write(unscoped)
    await store.write(scoped)

    await store.clear(StoreScope())

    assert [e.id for e in await store.find({}, limit=10)] == [scoped.id]


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


class _ClosingBackend(InMemoryBackend):
    def __init__(self) -> None:
        super().__init__()
        self.close_calls = 0

    async def aclose(self) -> None:
        self.close_calls += 1


class _NoCloseBackend:
    async def upsert(self, id, vector, payload) -> None: ...


async def test_aclose_delegates_to_backend_aclose():
    backend = _ClosingBackend()
    await VectorStore(backend).aclose()
    assert backend.close_calls == 1


async def test_aclose_is_a_no_op_for_backend_without_aclose():
    store = VectorStore(_NoCloseBackend())  # type: ignore[arg-type]
    await store.aclose()


async def test_async_with_closes_store_on_exit():
    backend = _ClosingBackend()
    async with VectorStore(backend) as store:
        assert isinstance(store, VectorStore)
        assert backend.close_calls == 0
    assert backend.close_calls == 1


async def test_async_with_closes_store_when_body_raises():
    backend = _ClosingBackend()
    with pytest.raises(RuntimeError, match="inside"):
        async with VectorStore(backend):
            raise RuntimeError("inside")
    assert backend.close_calls == 1


class _FailingCloseBackend(InMemoryBackend):
    async def aclose(self) -> None:
        raise ConnectionError("close failed")


async def test_async_with_keeps_body_error_when_close_also_fails(
    caplog: pytest.LogCaptureFixture,
):
    with caplog.at_level(logging.WARNING, logger="RT.retrieval.store"):
        with pytest.raises(RuntimeError, match="inside"):
            async with VectorStore(_FailingCloseBackend()):
                raise RuntimeError("inside")
    assert any("aclose" in r.getMessage() for r in caplog.records)


async def test_async_with_raises_close_error_on_clean_exit():
    with pytest.raises(ConnectionError, match="close failed"):
        async with VectorStore(_FailingCloseBackend()):
            pass


# ---------------------------------------------------------------------------
# Cross-loop safety (snapshot_path)
# ---------------------------------------------------------------------------


def test_snapshot_path_backend_survives_multiple_event_loops(tmp_path):
    """The same InMemoryBackend with snapshot_path must work across asyncio.run() calls.

    Each asyncio.run() creates a fresh event loop. An asyncio.Lock bound to a
    closed loop raises RuntimeError on the next run; the per-loop lock table
    avoids this.
    """
    path = tmp_path / "vec.json"
    backend = InMemoryBackend(snapshot_path=path)
    store = VectorStore(backend)

    entry = _make_entry()

    async def two_upserts(s, e):
        await asyncio.gather(s.write(e), s.write(_make_entry()))

    asyncio.run(two_upserts(store, entry))
    asyncio.run(two_upserts(store, entry))  # would raise RuntimeError before the fix

    reloaded = VectorStore(InMemoryBackend(snapshot_path=path))
    assert asyncio.run(reloaded.count()) >= 1

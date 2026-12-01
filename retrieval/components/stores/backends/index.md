# Store backends

`VectorStore` delegates all index I/O to a **backend** implementing the `VectorBackend` protocol. Three backends ship; pick by where you are on the dev → production curve.

```python
class VectorBackend(Protocol):
    async def upsert(self, id: str, vector: list[float], payload: dict) -> None: ...
    async def search(
        self, vector: list[float], top_k: int, filters: dict
    ) -> list[tuple[str, float, dict]]: ...
    async def delete(self, id: str) -> None: ...
    async def delete_where(self, filters: dict) -> None: ...
    async def list_where(self, filters: dict, limit: int) -> list[tuple[str, dict]]: ...
    async def count(self, filters: dict) -> int: ...
```

**Pick by infra, not features.** All three backends speak the same `VectorBackend` protocol; `runtime.retrieve()` behaves the same against all of them. The choice is about where you want the index to live.

______________________________________________________________________

## Initialization

`ChromaBackend`, `ChromaCloudBackend`, and `PgvectorBackend` must be initialised before use. All three expose an async `create(...)` factory that constructs and initialises in one call.

**Prefer `create()`** over manual `__init__` + `initialize()`:

```python
from railtracks.retrieval.stores import PgvectorBackend


async def pgvector():
    backend = await PgvectorBackend.create(
        dsn="postgresql://...", table="my_index", dim=1536
    )
```

`initialize()` is still available for cases where construction must stay synchronous (dependency injection containers, etc.):

```python
async def pgvector_init():
    backend = PgvectorBackend(dsn="postgresql://...")
    await backend.initialize()
```

`InMemoryVectorBackend` requires neither; ready immediately after construction.

______________________________________________________________________

## Closing

`VectorStore` is an async context manager. Leaving `async with` (or calling `await store.aclose()`) closes the backend: `PgvectorBackend` closes its connection pool and the Chroma backends drop their collection. `InMemoryVectorBackend` and `TurbovecBackend` already write their snapshot on every change, so they have nothing to close. Closing twice is safe.

```python
async def pgvector_scoped():
    backend = await PgvectorBackend.create(dsn="postgresql://...", dim=1536)
    async with VectorStore(backend) as store:
        await store.count()
    # The asyncpg pool is closed here, even if the body raised.
```

A custom backend can define an optional `async def aclose(self) -> None`; `VectorStore.aclose()` calls it when present. It is not part of the `VectorBackend` protocol.

______________________________________________________________________

## `InMemoryVectorBackend`

Fully in-process backend backed by a Python dict. No external dependencies. Cosine similarity is computed in pure Python.

```python
from railtracks.retrieval.stores import InMemoryVectorBackend, VectorStore

store = VectorStore(InMemoryVectorBackend())
```

### Distance metric

Same `DistanceMetric` enum as the other backends:

```python
from railtracks.retrieval.stores import DistanceMetric, InMemoryVectorBackend

backend = InMemoryVectorBackend(metric=DistanceMetric.L2)
```

| `DistanceMetric`   | Score formula             |
| ------------------ | ------------------------- |
| `COSINE` (default) | `cosine_similarity(q, v)` |
| `L2`               | `1 / (1 + ‖q - v‖)`       |
| `IP`               | `q · v` (raw dot product) |

### Snapshots

Snapshots persist the index between process restarts without external infrastructure. Pass `snapshot_path` and the store is saved to disk as JSON after every write or delete:

```python
    from pathlib import Path

    from railtracks.retrieval.stores import InMemoryVectorBackend, VectorStore

    store = VectorStore(InMemoryVectorBackend(snapshot_path=Path("index.json")))

    # The file is loaded automatically on next construction
    store2 = VectorStore(InMemoryVectorBackend(snapshot_path=Path("index.json")))
```

| Property         | Value                             |
| ---------------- | --------------------------------- |
| Install          | No extra dependencies             |
| Persistence      | Optional JSON snapshot            |
| Distance metrics | COSINE, L2, IP                    |
| Suitable for     | Development, tests, small corpora |

**When to use:** unit tests, demos, small (\<100k chunks) single-process workloads. If you're snapshotting more than once a second, you've outgrown this backend.

______________________________________________________________________

## `ChromaBackend`

Backend powered by [Chroma](https://www.trychroma.com/). Supports ephemeral (in-process), persistent (on-disk), and HTTP (remote server) client modes. For Chroma Cloud, use [`ChromaCloudBackend`](#chromacloudbackend).

```bash
pip install "railtracks[stores-chroma]"
```

```python
from railtracks.retrieval.stores import ChromaBackend, VectorStore


async def chroma():
    # Prefer create(): constructs and initialises in one step
    backend = await ChromaBackend.create("my-collection")
    store = VectorStore(backend)
```

### Client modes

| Mode       | When                          | Configuration                 |
| ---------- | ----------------------------- | ----------------------------- |
| Ephemeral  | No `path` or `host` given     | In-process, data lost on exit |
| Persistent | `path="/path/to/dir"`         | Data persisted to disk        |
| HTTP       | `host="localhost", port=8000` | Remote Chroma server          |

```python
    # Persistent on-disk
    backend = ChromaBackend("my-collection", path="/data/chroma")

    # Remote server
    backend = ChromaBackend("my-collection", host="chroma.internal", port=8000)
```

### Documents and content

Chroma stores text alongside each vector as a *Document*. Both Chroma backends map `StoreEntry.content` (equivalently, `Chunk.content`) to this field automatically — you don't need to set it separately. This is what Chroma displays in its UI and what server-side embedding functions receive. The content is stored only as the Document, not repeated in the entry's metadata; it is read back from the Document on search and listing.

### Distance metric

Chroma's `hnsw:space` is set at collection creation and **cannot be changed later**. Pick at create time:

```python
    from railtracks.retrieval.stores import ChromaBackend, DistanceMetric

    backend = ChromaBackend("my-collection", metric=DistanceMetric.L2)
```

| `DistanceMetric`   | Chroma space | Score formula              |
| ------------------ | ------------ | -------------------------- |
| `COSINE` (default) | `cosine`     | `1 - distance`             |
| `L2`               | `l2`         | `1 / (1 + sqrt(distance))` |
| `IP`               | `ip`         | `1 - distance`             |

If the collection already exists, its space must match `metric`: `initialize()` raises a `ValueError` otherwise, since converting its distances with another metric's formula would return wrong scores. Pass the matching `DistanceMetric`, or use a new collection name.

| Property         | Value                                             |
| ---------------- | ------------------------------------------------- |
| Install          | `pip install "railtracks[stores-chroma]"`         |
| Persistence      | Via client mode                                   |
| Distance metrics | COSINE, L2, IP                                    |
| Suitable for     | Prototyping, moderate corpora, self-hosted Chroma |

**When to use:** standalone apps where you want a real vector index without standing up Postgres.

______________________________________________________________________

## `ChromaCloudBackend`

Backend for [Chroma Cloud](https://www.trychroma.com/) — the managed Chroma service. Uses the same `stores-chroma` install as `ChromaBackend` but has a distinct constructor because the connection args are incompatible with local/HTTP modes.

```bash
pip install "railtracks[stores-chroma]"
```

```python
from railtracks.retrieval.stores import ChromaCloudBackend, VectorStore


async def chroma_cloud():
    backend = await ChromaCloudBackend.create(
        "my-collection",
        api_key="chk-...",
        tenant="my-tenant",
        database="my-database",
    )
    store = VectorStore(backend)
```

Embeddings must be generated client-side (e.g. via a railtracks embedder) and passed as `vector` on every write and search, exactly like the local `ChromaBackend`.

Chroma Dashboard semantic search

The Chroma Cloud dashboard's built-in semantic search requires an embedding model to be configured on the collection server-side. If you want that UI feature to work, make sure the model you use to embed your chunks is available as a Chroma-supported embedding function and configure it on the collection directly via the Chroma Cloud console.

### Distance metric

Works the same as for `ChromaBackend`: `metric` sets the collection's distance space when the collection is created, and the space cannot be changed later. A Cloud collection that already exists must use the same space as `metric`, or `initialize()` raises a `ValueError`. Collections created without an explicit space default to `l2`.

```python
    from railtracks.retrieval.stores import ChromaCloudBackend, DistanceMetric

    # metric sets the collection's distance space on creation; an existing
    # collection must already use the same space.
    backend = ChromaCloudBackend(
        "my-collection",
        api_key="chk-...",
        tenant="my-tenant",
        database="my-database",
        metric=DistanceMetric.L2,
    )
```

| `DistanceMetric`   | Chroma space | Score formula              |
| ------------------ | ------------ | -------------------------- |
| `COSINE` (default) | `cosine`     | `1 - distance`             |
| `L2`               | `l2`         | `1 / (1 + sqrt(distance))` |
| `IP`               | `ip`         | `1 - distance`             |

### Result limit

Chroma Cloud rejects a query that asks for more than 300 results, its default per-query quota. `ChromaCloudBackend` caps each search at `max_results` (300 by default): a larger `top_k` returns at most `max_results` results and emits a `UserWarning`. If Chroma has raised your account's quota, pass the new limit as `max_results`, or `max_results=None` to never cap.

| Property         | Value                                     |
| ---------------- | ----------------------------------------- |
| Install          | `pip install "railtracks[stores-chroma]"` |
| Persistence      | Managed by Chroma Cloud                   |
| Distance metrics | COSINE, L2, IP                            |
| Suitable for     | Managed Chroma Cloud deployments          |

**When to use:** when you want a fully managed vector store with no infrastructure to run. Requires a Chroma Cloud account.

______________________________________________________________________

## `PgvectorBackend`

Stores entries in a Postgres table with a `pgvector` column. Requires `asyncpg` and the `pgvector` Postgres extension.

```bash
pip install "railtracks[stores-vector]"
```

```python
from railtracks.retrieval.stores import PgvectorBackend


async def pgvector():
    backend = await PgvectorBackend.create(
        dsn="postgresql://...", table="my_index", dim=1536
    )
```

`initialize()` (called by `create()`) runs `CREATE EXTENSION IF NOT EXISTS vector` and `CREATE TABLE IF NOT EXISTS`; safe to call on every startup.

### Dimensionality

If you know the embedding dimension upfront, **pass `dim`**: it enables Postgres's typed `vector(N)` column and lets pgvector use `ivfflat` or `hnsw` indexes:

```python
    backend = PgvectorBackend(
        dsn="postgresql://user:pass@localhost/mydb",
        dim=1536,   # e.g. text-embedding-3-small
    )
```

Without `dim`, the column is an untyped `vector`. Queries still work but can't use the fast index types; fine for development, might cause issues in production once the table grows.

### Distance metric

```python
    from railtracks.retrieval.stores import DistanceMetric, PgvectorBackend

    backend = PgvectorBackend(dsn="...", metric=DistanceMetric.IP)
```

| `DistanceMetric`   | SQL operator | Score formula             |
| ------------------ | ------------ | ------------------------- |
| `COSINE` (default) | `<=>`        | `1 - distance`            |
| `L2`               | `<->`        | `1 / (1 + distance)`      |
| `IP`               | `<#>`        | `-distance` (dot product) |

| Property         | Value                                     |
| ---------------- | ----------------------------------------- |
| Install          | `pip install "railtracks[stores-vector]"` |
| Persistence      | Full Postgres durability                  |
| Distance metrics | COSINE, L2, IP                            |
| Suitable for     | Production, existing Postgres stacks      |

**When to use:** anywhere you already run Postgres. One backup story, one permissions story, one connection pool. The right default for production unless you have a strong reason for a managed vector DB.

______________________________________________________________________

## `TurbovecBackend`

Local compressed cosine search backed by Turbovec. It stores the index and a JSON metadata sidecar on disk when `snapshot_path` is provided.

```bash
pip install "railtracks[stores-turbovec]"
```

```python
from pathlib import Path

from railtracks.retrieval.stores import TurbovecBackend, VectorStore

store = VectorStore(TurbovecBackend(snapshot_path=Path("data/vectors.json")))
```

The backend supports cosine similarity and vector dimensions divisible by eight. Its `bit_width` setting accepts 2, 3, or 4. Keep the snapshot manifest and the index and payload files it references together when backing up or moving the store.

On x86, Turbovec wheels target x86-64-v2 (SSE4.2); runtime dispatch uses AVX2 or AVX-512 when available and has a scalar fallback. This extra stays opt-in because an x86-64 macOS wheel is not published.

| Property         | Value                                       |
| ---------------- | ------------------------------------------- |
| Install          | `pip install "railtracks[stores-turbovec]"` |
| Persistence      | Local snapshot files                        |
| Distance metrics | COSINE                                      |
| Suitable for     | Local compressed-vector search              |

______________________________________________________________________

## Choosing a backend

|                | InMemory           | Turbovec                | Chroma                   | ChromaCloud          | Pgvector               |
| -------------- | ------------------ | ----------------------- | ------------------------ | -------------------- | ---------------------- |
| Extra install  | None               | `stores-turbovec`       | `stores-chroma`          | `stores-chroma`      | `stores-vector`        |
| Persistence    | Optional snapshot  | Local snapshot          | Client-dependent         | Managed              | Postgres               |
| Scale          | Small (in-process) | Local compressed index  | Medium–Large             | Large                | Large                  |
| Infrastructure | None               | None                    | Chroma server (optional) | Chroma Cloud account | Postgres + pgvector    |
| Best for       | Tests & dev        | Local compressed search | Standalone apps          | Managed vector DB    | Postgres-native stacks |

______________________________________________________________________

## Custom backends

Any class satisfying the `VectorBackend` protocol works with `VectorStore`. Six methods (`upsert`, `search`, `delete`, `delete_where`, `list_where`, `count`) are the entire contract.

```python
from railtracks.retrieval.stores import VectorStore


class MyBackend:
    async def upsert(self, id: str, vector: list[float], payload: dict) -> None: ...

    async def search(
        self, vector: list[float], top_k: int, filters: dict
    ) -> list[tuple[str, float, dict]]: ...

    async def delete(self, id: str) -> None: ...

    async def delete_where(self, filters: dict) -> None: ...

    async def list_where(self, filters: dict, limit: int) -> list[tuple[str, dict]]: ...

    async def count(self, filters: dict) -> int: ...


store = VectorStore(MyBackend())
```

`filters` is a flat `dict[str, str]` built from the query's `metadata_filters` plus, for a scoped query, a `scope` key holding `StoreScope.to_key()` (the exact label set). Every entry's payload carries that `scope` key, alongside one `scope_<label>` key per label. Scalar `chunk_metadata` values are stored as `meta_<key>`, so metadata can never overwrite an entry field or a scope label; `VectorStore` adds the prefix to filter keys, so a custom backend only ever sees payload keys. **All keys must match** for an entry to be returned; there's no boolean logic at the backend layer.

# Ingestion

Ingestion is the write path. A loader produces `Document`s, the chunker splits them, the embedder vectorizes the chunks, and the store persists the result. `RetrievalRuntime` runs all four stages as an async stream without buffering the corpus and waiting for a stage to drain before the next one starts.

This page covers what you need to run that stream safely in production: streaming events, unreadable documents, re-ingest semantics, multi-tenant writes, sanitization, and the token guard.

For loader-specific details (TextLoader, PDFs, Hugging Face datasets, custom sources) see the [Ingestion components pages](https://docs.railtracks.org/retrieval/components/ingestion/base/index.md).

______________________________________________________________________

## `ingest_all`: one-shot summary

The simplest entry point. Drains the stream and returns an `IngestionStats`:

```python
async def main(runtime: RetrievalRuntime):
    # Drains the stream and returns an IngestionStats summary.
    stats = await runtime.ingest_all(TextLoader("./docs"))
    print(
        f"loaded={stats.documents_loaded} "
        f"chunks={stats.chunks_embedded} "
        f"skipped={stats.documents_skipped}"
    )
```

Use `ingest_all` for batch jobs and tests where you only care about the summary. Use `ingest` (below) anywhere you need to surface progress, react to failures, or stream events to another system.

If a JSON or Hugging Face content field contains a dictionary or list, normalize it at the loader boundary before chunking and embedding. The built-in [`JsonExtractor` and `ProseExtractor`](https://docs.railtracks.org/retrieval/components/ingestion/methods/#structured-content-extractors) preserve structure as valid JSON or labelled prose while leaving metadata raw.

______________________________________________________________________

## Streaming events

`runtime.ingest()` is an async generator. Each yield is a typed event - match on it to log, retry, or short-circuit:

```python
from railtracks.retrieval import (
    BatchIngested,
    DocumentFailed,
    DocumentSkipped,
    EmbeddingFailure,
    IngestCompleted,
    RetrievalRuntime,
)


async def stream(runtime: RetrievalRuntime, loader):
    async for event in runtime.ingest(loader):
        match event:
            case BatchIngested(document_id=did, embedded_chunks=ch, batch_index=i):
                print(f"  + doc={did} batch={i} chunks={len(ch)}")
            case EmbeddingFailure(errors=errs):
                print(f"  ! batch failed: {errs[0]}")
            case DocumentFailed(source=src, stage=stage, errors=errs):
                print(f"  ! {src} failed at {stage}: {errs[-1]!r}")
            case DocumentSkipped(source=src):
                print(f"  ~ skipped (unchanged): {src}")
            case IngestCompleted(stats=stats):
                print(f"done: {stats.chunks_embedded} chunks, {stats.documents_failed} failed")
```

| `.ingest(..)` event outputs | Meaning                                                                                                                                         |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `BatchIngested`             | A batch of chunks finished embedding and was written.                                                                                           |
| `EmbeddingFailure`          | A batch failed mid-flight. The stream continues; successful batches for the same document are still written.                                    |
| `DocumentFailed`            | A document could not be fully ingested. Its `stage` says whether loading, chunking, embedding, or the store write failed.                       |
| `DocumentSkipped`           | The document's `source` + `content_hash` matches an existing entry; no embedding call was made.                                                 |
| `IngestCompleted`           | Always the last event of a run that finishes. `stats` holds the same `IngestionStats` that `ingest_all` returns. Not yielded if the run raises. |

Failures are surfaced as events, not raised. This results in bulk re-indexing across thousands of documents not aborting due to one bad file or one batch failure.

______________________________________________________________________

## Unreadable and failing documents

One bad document never ends the run by default. A file that isn't valid UTF-8, a corrupt or encrypted PDF, or a bucket object with a text extension that doesn't decode is reported as a `DocumentFailed` and the rest of the corpus is still ingested. The same applies when a sanitizer, the chunker, or a store write raises for one document. Binary objects without a text extension, such as images, are still skipped with a warning.

`DocumentFailed.stage` tells you where it failed:

| `stage`   | What happened                                                                                     | What is in the store                                                          |
| --------- | ------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `"load"`  | The loader could not read the source. `document_id` is `None`; `source` names the file or object. | Any documents the source yielded before the error, such as earlier PDF pages. |
| `"chunk"` | The chunker raised.                                                                               | Nothing new; any prior version is untouched.                                  |
| `"embed"` | At least one embedding batch failed, or a chunk exceeded `max_tokens`.                            | The successful batches, so the document is partial.                           |
| `"store"` | A store read or write raised.                                                                     | Whatever was written before the error, so the document may be partial.        |

`IngestionStats.failed_documents` collects every `DocumentFailed` from an `ingest_all` run. Sources that failed to load count toward `documents_failed` but not `documents_loaded`.

Pass `on_error="raise"` to `RetrievalRuntime` to stop at the first failing document instead. Failed embedding batches are still reported rather than raised in this mode. Two errors always propagate regardless of `on_error`, because the run cannot usefully continue past them: `EmbeddingModelMismatchError`, and any exception a loader raises out of its own `astream()` (for example a failed bucket listing), since a stream that has raised cannot resume.

______________________________________________________________________

## Re-ingest semantics

```python
from railtracks.retrieval import Document, DocumentType

class SampleLoader(BaseDocumentLoader):

    doc = Document(content="...", type=DocumentType.TEXT, source="handbook.md")
    async def astream(self):
        yield self.doc

async def reingest(runtime: RetrievalRuntime):
    # Same Document.id → upsert. The runtime clears prior chunks for this
    # document after the first batch succeeds, then writes the new ones.
    # A full embedding failure leaves the prior version intact.
    await runtime.ingest_all(loader=SampleLoader())

    # Same source + identical content → skipped via SHA-256 content_hash lookup.
    # ingest() yields DocumentSkipped without calling the embedder.
    await runtime.ingest_all(loader=SampleLoader())
```

Two paths, both safe to re-run on the same loader:

- **Upsert by `Document.id`.** Calling `ingest` with a `Document` whose `id` already exists in the store triggers `store.delete_where({"document_id": ...})` after the *first successful batch* lands, then writes the new chunks. If every batch fails, the delete never fires and the prior version is preserved.
- **Skip by `source` + content hash.** The runtime SHA-256s each document's content and looks it up via `store.find`. If a row with the same `source` and `content_hash` exists, the runtime yields `DocumentSkipped` without calling the embedder. This is what makes `ingest()` cheaply idempotent against a stable source.

______________________________________________________________________

## Multi-tenant writes

Pass `StoreScope` per call to allow stores to hold multi-tenants:

```python
from railtracks.retrieval.stores import StoreScope  # noqa: E402


async def multitenant_write():
    # One runtime, one store, one set of infrastructure. Scope is a
    # per-call parameter — not a constructor argument — because it's
    # request-level context, not runtime config.
    runtime = RetrievalRuntime(
        chunker=RecursiveCharacterChunker(chunk_size=800),
        embedder=OpenAIEmbedding(),
        store=VectorStore(InMemoryVectorBackend()),
    )

    await runtime.ingest_all(
        TextLoader("./alice_docs"), scope=StoreScope(labels={"user_id": "alice"})
    )
    await runtime.ingest_all(
        TextLoader("./bob_docs"), scope=StoreScope(labels={"user_id": "bob"})
    )

    # Reads pass scope the same way; nothing crosses tenants.
    await runtime.retrieve("favorite color", scope=StoreScope(labels={"user_id": "alice"}))
```

`StoreScope` wraps an open `labels: Mapping[str, Any]`. Pick whichever axes fit your tenancy model. `{"user_id": "alice"}` for SaaS, `{"organization": "acme", "environment": "prod"}` for B2B, anything else that makes sense. Each label becomes a mandatory equality filter on every write and read. One store can back any number of tenants; the cost of multi-tenancy is the cost of one extra payload field.

Scope is request-level context, not runtime config; that's why it lives on `ingest()` / `ingest_all()` / `retrieve()` rather than on the constructor. Single-tenant callers just omit it.

Ingest only looks at entries with exactly the scope it was given: the unchanged-document skip and the replacement of a changed document never touch another tenant's copy, and an unscoped ingest (`scope=None`) only sees unscoped entries. `delete_document(document_id, scope=...)` follows the same rule. Two tenants that ingest the same `source` share a document id, so pass the scope to delete one tenant's copy; to delete every copy, call `runtime.store.delete_where({"document_id": str(document_id)})`.

Entries written before scopes matched exactly

Entries written by an earlier version have no `scope` key, so reads (scoped or not, except with `ALL_SCOPES`), the skip check and the replace-on-change step don't see them. This includes single-tenant stores: a plain `retrieve()` returns nothing from old entries. They also store chunk metadata without the `meta_` prefix, so metadata filters don't match them and their scalar metadata isn't read back. Re-ingest that data into a new collection or table after upgrading.

______________________________________________________________________

## Sanitizing loaders

`SanitizingLoader(inner, sanitizer)` wraps any loader and passes every `Document` through your `Sanitizer` before it reaches the chunker. The `Sanitizer` protocol is one method: `.sanitize(document: Document) -> Document` (sync or async). Use it for PII redaction or any per-document normalization:

```python
import re

from railtracks.retrieval.loaders import SanitizingLoader, TextLoader


class EmailRedactor:
    """Implements the Sanitizer protocol: .sanitize(Document) -> Document.
    Stateful by design — real redactors hold compiled regexes, denylists,
    or an async client to a DLP service."""

    EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")

    def sanitize(self, document: Document) -> Document:
        document.content = self.EMAIL.sub("[REDACTED]", document.content)
        return document


# Wrap any loader. Sanitizer runs once per Document, before chunking.
loader: BaseDocumentLoader = SanitizingLoader(TextLoader("./hr_docs"), sanitizer=EmailRedactor())
```

If `sanitize` raises, that document is dropped rather than ingested unsanitized: `SanitizingLoader` yields a `LoadFailure` in its place, and the runtime reports it as a `DocumentFailed` with `stage="load"`.

Sanitization runs once per document, not per chunk; content_hash is computed on the sanitized text, so the skip-by-hash path stays accurate.

______________________________________________________________________

## Audit hooks

`on_ingest=callback` fires for every event the stream yields. Especially useful with `ingest_all`, where you never see events directly and the hook is your only window into per-batch progress. Use it for audit logs, metrics, or write-ahead logging:

```python
def audit(event):
    # Sync hook — runs inline with the ingest stream. Keep it cheap:
    # logging, in-process counters, metrics .inc() calls.
    print(f"[audit] {type(event).__name__}: {event}")


async def audit_async(event):
    # Async hooks are awaited before the event is yielded, so a slow hook
    # slows the stream. Stand-in for a real async client (asyncpg, aiohttp).
    ...


def build_with_hook():
    return RetrievalRuntime(
        chunker=RecursiveCharacterChunker(chunk_size=800),
        embedder=OpenAIEmbedding(),
        store=VectorStore(InMemoryVectorBackend()),
        on_ingest=audit,
    )


def build_with_async_hook():
    return RetrievalRuntime(
        chunker=RecursiveCharacterChunker(chunk_size=800),
        embedder=OpenAIEmbedding(),
        store=VectorStore(InMemoryVectorBackend()),
        on_ingest=audit_async,
    )
```

The callback can be a plain function or an `async def`; an async callback is awaited before the event is yielded. Either way it runs inline with the ingest stream, so a slow hook (DB writes, HTTP webhooks) slows ingestion and an exception it raises ends the run. The final call receives `IngestCompleted`. Hand slow work to a queue or background worker if the stream must keep moving; a callback that returns an `asyncio.Task` (for example `lambda e: asyncio.create_task(send(e))`) is not awaited, so the task keeps running in the background.

______________________________________________________________________

## Token guard

Embedding providers reject oversize inputs server-side. `max_tokens` drops those chunks pre-flight and surfaces them as `EmbeddingFailure` events instead of provider 400s:

```python
def build_with_token_guard():
    # Chunks above 8000 tokens are dropped pre-flight and surface as
    # EmbeddingFailure events rather than provider-side 400s. A default
    # TiktokenTokenizer is wired up automatically when max_tokens is set.
    return RetrievalRuntime(
        chunker=RecursiveCharacterChunker(chunk_size=2000),
        embedder=OpenAIEmbedding(model="text-embedding-3-small"),
        store=VectorStore(InMemoryVectorBackend()),
        max_tokens=8000,  # OpenAI's text-embedding-3 hard cap is 8191
    )
```

When `max_tokens` is set without a tokenizer, `RetrievalRuntime` wires up `TiktokenTokenizer` automatically. Override with `tokenizer=...` if you need a non-OpenAI tokenizer.

**Pick the limit conservatively.** OpenAI's text-embedding-3 family caps at 8191 tokens; setting `max_tokens=8000` leaves headroom for whatever the provider counts differently than tiktoken.

______________________________________________________________________

## Related

- **[Retrieval](https://docs.railtracks.org/retrieval/runtime/retrieval/index.md)**: the read path: `retrieve()`, filters, scope overrides, and patterns for wiring retrieval into an agent.
- **[Components → Ingestion](https://docs.railtracks.org/retrieval/components/ingestion/base/index.md)**: the built-in loaders, the `Document` shape, custom loaders.
- **[Components → Design](https://docs.railtracks.org/retrieval/components/design/index.md)**: internals: streaming concurrency model, the `Store` protocol, stage contracts.

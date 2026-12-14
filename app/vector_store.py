import hashlib
import os
from pathlib import Path

import chromadb

from app.config import DEFAULT_CONFIG

DEFAULT_DB_PATH = DEFAULT_CONFIG.db_path
DEFAULT_COLLECTION_NAME = DEFAULT_CONFIG.collection_name


def get_configured_max_distance(
    default: float = DEFAULT_CONFIG.max_distance,
) -> float:
    """Read configurable cosine distance threshold from RAG_MAX_DISTANCE env var."""
    raw_value = os.getenv("RAG_MAX_DISTANCE")
    if raw_value is None or not raw_value.strip():
        return default

    threshold = float(raw_value)
    if threshold < 0:
        raise ValueError("RAG_MAX_DISTANCE cannot be negative.")
    return threshold


def create_vector_store(
    persist_directory: str = DEFAULT_DB_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
):
    """Initialize or open a persistent ChromaDB collection."""
    client = chromadb.PersistentClient(path=persist_directory)

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    return collection


def build_document_id(source_identifier: str, doc_hash: str) -> str:
    """Build a stable, unique document identifier from source and content hash."""
    raw = f"{source_identifier}:{doc_hash}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def sanitize_source_path(source_path: str | None, fallback_name: str) -> str:
    """Normalize source path without leaking host home directory paths."""
    if not source_path:
        return fallback_name
    path_obj = Path(source_path)
    if path_obj.is_absolute():
        try:
            return path_obj.relative_to(Path.cwd()).as_posix()
        except ValueError:
            return path_obj.name or fallback_name
    return path_obj.as_posix()


def find_document_by_hash(collection, doc_hash: str) -> dict | None:
    """Return existing document metadata if identical content hash is already stored."""
    if not doc_hash or collection.count() == 0:
        return None
    existing = collection.get(
        where={"doc_hash": doc_hash},
        limit=1,
        include=["metadatas"],
    )
    metadatas = existing.get("metadatas") or []
    if not metadatas:
        return None
    meta = metadatas[0] or {}
    return {
        "doc_id": meta.get("doc_id"),
        "document_name": meta.get("document_name") or meta.get("source"),
        "source_path": meta.get("source_path"),
        "doc_hash": meta.get("file_hash") or meta.get("doc_hash") or doc_hash,
    }


def list_indexed_documents(collection) -> list[dict]:
    """List unique indexed documents with chunk counts and page coverage."""
    if collection.count() == 0:
        return []
    records = collection.get(include=["metadatas"])
    docs_map: dict[str, dict] = {}
    for meta in records.get("metadatas") or []:
        if not meta:
            continue
        doc_id = meta.get("doc_id") or "unknown"
        entry = docs_map.setdefault(
            doc_id,
            {
                "doc_id": doc_id,
                "document_name": meta.get("document_name") or meta.get("source") or "unknown.pdf",
                "file_hash": meta.get("file_hash") or meta.get("doc_hash") or "",
                "chunk_count": 0,
                "pages": set(),
            },
        )
        entry["chunk_count"] += 1
        page_num = meta.get("page_number")
        if isinstance(page_num, int):
            entry["pages"].add(page_num)

    result = [
        {
            "doc_id": entry["doc_id"],
            "document_name": entry["document_name"],
            "file_hash": entry["file_hash"],
            "chunk_count": entry["chunk_count"],
            "page_count": len(entry["pages"]),
        }
        for entry in docs_map.values()
    ]
    result.sort(key=lambda item: (item["document_name"], item["doc_id"]))
    return result


def _compute_chunks_hash(chunks: list[dict], source: str) -> str:
    """Fallback deterministic hash when callers do not pass a PDF file hash."""
    hasher = hashlib.sha256()
    hasher.update(source.encode("utf-8"))
    for chunk in chunks:
        hasher.update(str(chunk.get("page_number", "")).encode("utf-8"))
        hasher.update(chunk["text"].encode("utf-8"))
    return hasher.hexdigest()


def is_document_indexed(
    collection,
    doc_hash: str,
    source: str | None = None,
    source_path: str | None = None,
) -> bool:
    """Return True if an unchanged document with the same hash is already stored."""
    filters = [{"doc_hash": doc_hash}]
    if source_path is not None:
        filters.append({"source_path": str(source_path)})
    elif source is not None:
        filters.append({"source": source})

    where_clause = filters[0] if len(filters) == 1 else {"$and": filters}
    existing = collection.get(where=where_clause, limit=1, include=[])
    return bool(existing.get("ids"))


def store_document_chunks(
    chunks: list[dict],
    embeddings,
    collection,
    source: str | None = None,
    doc_hash: str | None = None,
    source_path: str | None = None,
) -> dict:
    """Store or update document chunks incrementally without wiping unrelated documents."""
    if not chunks:
        raise ValueError("Cannot store empty chunks.")

    if len(chunks) != len(embeddings):
        raise ValueError(
            "The number of chunks must match the number of embeddings."
        )

    doc_source = source or chunks[0].get("source") or "unknown.pdf"
    resolved_source_path = sanitize_source_path(source_path, doc_source)
    resolved_hash = doc_hash or _compute_chunks_hash(chunks, resolved_source_path)

    existing_by_hash = find_document_by_hash(collection, resolved_hash)
    if existing_by_hash is not None:
        if (
            existing_by_hash.get("document_name") == doc_source
            and (
                source_path is None
                or existing_by_hash.get("source_path") in (None, resolved_source_path)
            )
        ):
            return {
                "stored": False,
                "status": "skipped",
                "doc_id": existing_by_hash.get("doc_id"),
                "doc_hash": resolved_hash,
                "stale_removed": 0,
            }

    # Remove only stale chunks belonging to this specific document (never the whole collection).
    existing_for_source = collection.get(
        where={"source": doc_source},
        include=["metadatas"],
    )
    stale_ids: list[str] = []
    for existing_id, meta in zip(
        existing_for_source.get("ids", []),
        existing_for_source.get("metadatas", []),
    ):
        existing_path = (meta or {}).get("source_path")
        if source_path is None or existing_path is None or existing_path == resolved_source_path:
            stale_ids.append(existing_id)

    if stale_ids:
        collection.delete(ids=stale_ids)

    doc_id = build_document_id(resolved_source_path, resolved_hash)
    embeddings_list = (
        embeddings.tolist() if hasattr(embeddings, "tolist") else list(embeddings)
    )

    collection.upsert(
        ids=[f"{doc_id}_chunk_{i}" for i in range(len(chunks))],
        documents=[chunk["text"] for chunk in chunks],
        embeddings=embeddings_list,
        metadatas=[
            {
                "doc_id": doc_id,
                "doc_hash": resolved_hash,
                "file_hash": resolved_hash,
                "document_name": doc_source,
                "chunk_index": i,
                "page_number": chunk["page_number"],
                "source": chunk.get("source", doc_source),
                "source_path": resolved_source_path,
            }
            for i, chunk in enumerate(chunks)
        ],
    )

    return {
        "stored": True,
        "status": "updated" if stale_ids else "indexed",
        "doc_id": doc_id,
        "doc_hash": resolved_hash,
        "stale_removed": len(stale_ids),
    }


def add_chunks_to_store(
    chunks: list[dict],
    embeddings,
    collection,
    source: str | None = None,
    doc_hash: str | None = None,
    source_path: str | None = None,
) -> bool:
    """Store document chunks incrementally without wiping unrelated documents.

    Returns True if chunks were inserted/updated, or False if skipped as unchanged.
    """
    result = store_document_chunks(
        chunks=chunks,
        embeddings=embeddings,
        collection=collection,
        source=source,
        doc_hash=doc_hash,
        source_path=source_path,
    )
    return bool(result["stored"])


def filter_results_by_distance(
    results: dict,
    max_distance: float | None = None,
) -> list[dict]:
    """Convert raw ChromaDB query output into distance-filtered evidence records."""
    if max_distance is not None and max_distance < 0:
        raise ValueError("max_distance cannot be negative.")

    documents = (results.get("documents") or [[]])[0]
    ids = (results.get("ids") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    evidence: list[dict] = []
    for chunk_id, doc_text, metadata, distance in zip(
        ids, documents, metadatas, distances
    ):
        if max_distance is not None and distance > max_distance:
            continue
        evidence.append(
            {
                "id": chunk_id,
                "text": doc_text,
                "metadata": metadata or {},
                "distance": float(distance),
            }
        )

    evidence.sort(key=lambda item: item["distance"])
    return evidence


def search_similar_chunks(
    query_embedding,
    collection,
    n_results: int = 5,
    max_distance: float | None = None,
    where: dict | None = None,
) -> dict:
    """Query ChromaDB for similar chunks, optionally filtering by cosine distance."""
    if n_results <= 0:
        raise ValueError("n_results must be greater than 0.")

    if max_distance is not None and max_distance < 0:
        raise ValueError("max_distance cannot be negative.")

    collection_count = collection.count()

    if collection_count == 0:
        return {
            "documents": [[]],
            "ids": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }

    query_vector = (
        query_embedding.tolist()
        if hasattr(query_embedding, "tolist")
        else list(query_embedding)
    )

    query_kwargs = {
        "query_embeddings": [query_vector],
        "n_results": min(n_results, collection_count),
        "include": ["documents", "metadatas", "distances"],
    }
    if where is not None:
        query_kwargs["where"] = where

    raw_results = collection.query(**query_kwargs)

    if max_distance is None:
        return raw_results

    filtered = filter_results_by_distance(raw_results, max_distance=max_distance)
    return {
        "ids": [[item["id"] for item in filtered]],
        "documents": [[item["text"] for item in filtered]],
        "metadatas": [[item["metadata"] for item in filtered]],
        "distances": [[item["distance"] for item in filtered]],
    }
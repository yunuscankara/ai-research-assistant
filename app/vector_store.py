import hashlib
import json
import os
from datetime import datetime, timezone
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
    """Normalize source path without exposing user home directories in metadata/logs."""
    if not source_path:
        return fallback_name
    path_obj = Path(source_path)
    if path_obj.is_absolute():
        try:
            return path_obj.relative_to(Path.cwd()).as_posix()
        except ValueError:
            home_dir = Path.home()
            try:
                rel_home = path_obj.relative_to(home_dir).as_posix()
                return f"~/{rel_home}" if rel_home != "." else "~"
            except ValueError:
                # System temp paths (e.g., /var/folders, /tmp) contain no username and keep tests resolvable.
                return path_obj.as_posix()
    return path_obj.as_posix()


def resolve_stored_source_path(source_path: str | None) -> Path | None:
    """Expand a stored sanitized source path back into a filesystem Path if present."""
    if not source_path:
        return None
    return Path(source_path).expanduser()


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _parse_warnings_metadata(raw_warnings) -> list[str]:
    """Decode scalar serialized warnings metadata back into a list of strings."""
    if not raw_warnings or not isinstance(raw_warnings, str):
        return []
    try:
        parsed = json.loads(raw_warnings)
        if isinstance(parsed, list):
            return [str(w) for w in parsed if str(w)]
    except ValueError:
        return [raw_warnings]
    return []


def _aggregate_documents(records: dict) -> list[dict]:
    """Aggregate ChromaDB records into structured document registry entries."""
    ids = records.get("ids") or []
    metadatas = records.get("metadatas") or []
    docs_map: dict[str, dict] = {}

    for chunk_id, meta in zip(ids, metadatas):
        if not meta:
            continue
        doc_id = meta.get("doc_id") or "unknown"
        doc_name = meta.get("document_name") or meta.get("source") or "unknown.pdf"
        file_hash = meta.get("file_hash") or meta.get("doc_hash") or ""
        entry = docs_map.get(doc_id)
        if entry is None:
            file_size = meta.get("file_size_bytes")
            total_pages = meta.get("total_pages")
            entry = {
                "doc_id": doc_id,
                "document_name": doc_name,
                "file_hash": file_hash,
                "source_path": meta.get("source_path"),
                "file_size_bytes": int(file_size)
                if isinstance(file_size, int) and not isinstance(file_size, bool)
                else None,
                "total_pages_reported": int(total_pages)
                if isinstance(total_pages, int) and not isinstance(total_pages, bool)
                else None,
                "indexed_at": meta.get("indexed_at"),
                "last_updated_at": meta.get("last_updated_at"),
                "status": meta.get("status") or "indexed",
                "extraction_warnings": _parse_warnings_metadata(
                    meta.get("extraction_warnings")
                ),
                "chunk_count": 0,
                "chunk_ids": [],
                "pages": set(),
            }
            docs_map[doc_id] = entry

        entry["chunk_count"] += 1
        entry["chunk_ids"].append(chunk_id)
        page_num = meta.get("page_number")
        if isinstance(page_num, int) and not isinstance(page_num, bool) and page_num >= 1:
            entry["pages"].add(page_num)

    result = [
        {
            "doc_id": entry["doc_id"],
            "document_name": entry["document_name"],
            "file_hash": entry["file_hash"],
            "source_path": entry["source_path"],
            "page_count": (
                entry["total_pages_reported"]
                if entry["total_pages_reported"] is not None
                else len(entry["pages"])
            ),
            "extracted_page_count": len(entry["pages"]),
            "chunk_count": entry["chunk_count"],
            "file_size_bytes": entry["file_size_bytes"],
            "indexed_at": entry["indexed_at"],
            "last_updated_at": entry["last_updated_at"],
            "status": entry["status"],
            "extraction_warnings": entry["extraction_warnings"],
        }
        for entry in docs_map.values()
    ]
    result.sort(key=lambda item: (item["document_name"], item["doc_id"]))
    return result


def list_indexed_documents(collection) -> list[dict]:
    """List unique indexed documents with metadata, chunk counts, and page coverage."""
    if collection.count() == 0:
        return []
    records = collection.get(include=["metadatas"])
    return _aggregate_documents(records)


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


def store_document_chunks(
    chunks: list[dict],
    embeddings,
    collection,
    source: str | None = None,
    doc_hash: str | None = None,
    source_path: str | None = None,
    file_size_bytes: int | None = None,
    total_pages: int | None = None,
    warnings: list[str] | None = None,
    indexed_at: str | None = None,
    last_updated_at: str | None = None,
    replace_doc_id: str | None = None,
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
    if existing_by_hash is not None and replace_doc_id is None:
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

    # Remove only stale chunks belonging to this exact document (never the whole collection).
    stale_ids: list[str] = []
    preserved_indexed_at = indexed_at
    if replace_doc_id is not None:
        existing_for_doc = collection.get(
            where={"doc_id": replace_doc_id},
            include=["metadatas"],
        )
        for existing_id, meta in zip(
            existing_for_doc.get("ids", []),
            existing_for_doc.get("metadatas", []),
        ):
            stale_ids.append(existing_id)
            if preserved_indexed_at is None and meta and meta.get("indexed_at"):
                preserved_indexed_at = meta.get("indexed_at")
    else:
        existing_for_source = collection.get(
            where={"source": doc_source},
            include=["metadatas"],
        )
        for existing_id, meta in zip(
            existing_for_source.get("ids", []),
            existing_for_source.get("metadatas", []),
        ):
            existing_path = (meta or {}).get("source_path")
            if source_path is None or existing_path is None or existing_path == resolved_source_path:
                stale_ids.append(existing_id)
                if preserved_indexed_at is None and meta and meta.get("indexed_at"):
                    preserved_indexed_at = meta.get("indexed_at")

    if stale_ids:
        collection.delete(ids=stale_ids)

    now_iso = last_updated_at or _utc_now_iso()
    final_indexed_at = preserved_indexed_at or now_iso
    status_label = "updated" if stale_ids else "indexed"
    warnings_json = json.dumps(warnings, ensure_ascii=False) if warnings else ""

    doc_id = build_document_id(resolved_source_path, resolved_hash)
    embeddings_list = (
        embeddings.tolist() if hasattr(embeddings, "tolist") else list(embeddings)
    )

    metadatas: list[dict] = []
    for i, chunk in enumerate(chunks):
        meta = {
            "doc_id": doc_id,
            "doc_hash": resolved_hash,
            "file_hash": resolved_hash,
            "document_name": doc_source,
            "chunk_index": i,
            "page_number": chunk["page_number"],
            "source": chunk.get("source", doc_source),
            "source_path": resolved_source_path,
            "indexed_at": final_indexed_at,
            "last_updated_at": now_iso,
            "status": status_label,
        }
        if file_size_bytes is not None:
            meta["file_size_bytes"] = int(file_size_bytes)
        if total_pages is not None:
            meta["total_pages"] = int(total_pages)
        if warnings_json:
            meta["extraction_warnings"] = warnings_json
        metadatas.append(meta)

    collection.upsert(
        ids=[f"{doc_id}_chunk_{i}" for i in range(len(chunks))],
        documents=[chunk["text"] for chunk in chunks],
        embeddings=embeddings_list,
        metadatas=metadatas,
    )

    return {
        "stored": True,
        "status": status_label,
        "doc_id": doc_id,
        "doc_hash": resolved_hash,
        "indexed_at": final_indexed_at,
        "last_updated_at": now_iso,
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
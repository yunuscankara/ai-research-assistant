from pathlib import Path

from app.chunker import split_pages_into_chunks
from app.config import DEFAULT_CONFIG
from app.embedding import generate_embeddings
from app.pdf_reader import (
    compute_file_hash,
    extract_document_with_report,
    validate_pdf_file,
)
from app.vector_store import (
    _aggregate_documents,
    list_indexed_documents,
    resolve_stored_source_path,
    sanitize_source_path,
    store_document_chunks,
)


class DocumentNotFoundError(LookupError):
    """Raised when a requested document ID does not exist in ChromaDB."""


def list_documents(collection) -> list[dict]:
    """Return all indexed documents sorted by document_name and doc_id."""
    return list_indexed_documents(collection)


def get_document_details(collection, doc_id: str) -> dict:
    """Return comprehensive metadata and integrity summary for a single document ID."""
    cleaned_id = (doc_id or "").strip()
    if not cleaned_id:
        raise ValueError("doc_id cannot be empty.")

    if collection.count() == 0:
        raise DocumentNotFoundError(f"Document '{cleaned_id}' not found (collection is empty).")

    records = collection.get(
        where={"doc_id": cleaned_id},
        include=["metadatas"],
    )
    ids = records.get("ids") or []
    if not ids:
        raise DocumentNotFoundError(f"Document '{cleaned_id}' not found.")

    aggregated = _aggregate_documents(records)
    if not aggregated:
        raise DocumentNotFoundError(f"Document '{cleaned_id}' has no readable metadata.")

    details = dict(aggregated[0])
    resolved_path = resolve_stored_source_path(details.get("source_path"))
    details["source_exists"] = bool(resolved_path and resolved_path.is_file())
    details["chunk_ids"] = list(ids)
    return details


def delete_document(collection, doc_id: str) -> dict:
    """Safely delete only chunks matching the exact doc_id and verify removal."""
    cleaned_id = (doc_id or "").strip()
    if not cleaned_id:
        raise ValueError("doc_id cannot be empty.")

    before_total = collection.count()
    if before_total == 0:
        return {
            "deleted": False,
            "status": "not_found",
            "doc_id": cleaned_id,
            "document_name": None,
            "chunks_deleted": 0,
            "remaining_for_doc_id": 0,
            "collection_total_before": 0,
            "collection_total_after": 0,
        }

    records = collection.get(
        where={"doc_id": cleaned_id},
        include=["metadatas"],
    )
    exact_ids = list(records.get("ids") or [])
    if not exact_ids:
        return {
            "deleted": False,
            "status": "not_found",
            "doc_id": cleaned_id,
            "document_name": None,
            "chunks_deleted": 0,
            "remaining_for_doc_id": 0,
            "collection_total_before": before_total,
            "collection_total_after": before_total,
        }

    first_meta = (records.get("metadatas") or [{}])[0] or {}
    doc_name = first_meta.get("document_name") or first_meta.get("source") or "unknown.pdf"

    # Delete ONLY the exact matching chunk IDs (never the whole collection or broad filters).
    collection.delete(ids=exact_ids)

    verification = collection.get(where={"doc_id": cleaned_id}, include=[])
    remaining = len(verification.get("ids") or [])
    after_total = collection.count()

    if remaining != 0:
        raise RuntimeError(
            f"Deletion verification failed for doc_id='{cleaned_id}': {remaining} chunks still remain."
        )

    return {
        "deleted": True,
        "status": "deleted",
        "doc_id": cleaned_id,
        "document_name": doc_name,
        "chunks_deleted": len(exact_ids),
        "remaining_for_doc_id": remaining,
        "collection_total_before": before_total,
        "collection_total_after": after_total,
    }


def reindex_document(
    collection,
    doc_id: str,
    model,
    pdf_path: str | None = None,
    chunk_size: int = DEFAULT_CONFIG.chunk_size,
    overlap: int = DEFAULT_CONFIG.chunk_overlap,
    max_file_size_mb: float | None = DEFAULT_CONFIG.max_pdf_size_mb,
    max_pages: int | None = DEFAULT_CONFIG.max_pdf_pages,
    batch_size: int = DEFAULT_CONFIG.embedding_batch_size,
) -> dict:
    """Re-validate, re-hash, and conditionally re-index a single existing document."""
    cleaned_id = (doc_id or "").strip()
    if not cleaned_id:
        raise ValueError("doc_id cannot be empty.")

    details = get_document_details(collection, cleaned_id)
    old_chunk_count = details["chunk_count"]
    old_hash = details["file_hash"]
    doc_name = details["document_name"]
    old_indexed_at = details.get("indexed_at")

    if pdf_path:
        candidate_path = Path(pdf_path)
    else:
        resolved = resolve_stored_source_path(details.get("source_path"))
        candidate_path = resolved if resolved is not None else Path(doc_name)

    if not candidate_path.exists() or not candidate_path.is_file():
        raise FileNotFoundError(
            f"Original PDF for doc_id '{cleaned_id}' ('{doc_name}') is missing or unreachable. "
            "Existing vector records were preserved."
        )

    validated_path, size_bytes = validate_pdf_file(
        str(candidate_path),
        max_file_size_mb=max_file_size_mb,
        max_pages=max_pages,
    )
    new_hash = compute_file_hash(str(validated_path))

    if old_hash and new_hash == old_hash:
        return {
            "status": "unchanged",
            "updated": False,
            "doc_id": cleaned_id,
            "new_doc_id": cleaned_id,
            "document_name": doc_name,
            "file_hash": new_hash,
            "old_chunk_count": old_chunk_count,
            "new_chunk_count": old_chunk_count,
            "warnings": [],
            "message": "Original PDF SHA-256 hash matches indexed records; re-embedding skipped.",
        }

    extraction_report = extract_document_with_report(
        str(validated_path),
        max_file_size_mb=max_file_size_mb,
        max_pages=max_pages,
    )
    pages = extraction_report["pages"]
    chunks = split_pages_into_chunks(
        pages,
        chunk_size=chunk_size,
        overlap=overlap,
        source=validated_path.name,
    )

    warnings: list[str] = []
    if extraction_report["empty_pages"]:
        warnings.append(
            f"Skipped empty pages without extractable text: {extraction_report['empty_pages']}"
        )
    if extraction_report["failed_pages"]:
        failed_nums = [p["page_number"] for p in extraction_report["failed_pages"]]
        warnings.append(f"Failed to parse pages: {failed_nums}")

    if not chunks:
        raise ValueError(
            f"Re-indexing '{validated_path.name}' produced 0 chunks. Existing vector records were preserved."
        )

    embeddings = generate_embeddings(
        [chunk["text"] for chunk in chunks],
        model,
        batch_size=batch_size,
    )
    safe_source_path = sanitize_source_path(str(validated_path), validated_path.name)
    store_info = store_document_chunks(
        chunks=chunks,
        embeddings=embeddings,
        collection=collection,
        source=validated_path.name,
        doc_hash=new_hash,
        source_path=safe_source_path,
        file_size_bytes=size_bytes,
        total_pages=extraction_report["total_pages"],
        warnings=warnings,
        indexed_at=old_indexed_at,
        replace_doc_id=cleaned_id,
    )

    return {
        "status": "updated",
        "updated": True,
        "doc_id": cleaned_id,
        "new_doc_id": store_info["doc_id"],
        "document_name": validated_path.name,
        "file_hash": new_hash,
        "old_chunk_count": old_chunk_count,
        "new_chunk_count": len(chunks),
        "pages_count": len(pages),
        "total_pages": extraction_report["total_pages"],
        "indexed_at": store_info.get("indexed_at"),
        "last_updated_at": store_info.get("last_updated_at"),
        "warnings": warnings,
        "message": "Document updated cleanly.",
    }


def check_documents_integrity(collection) -> dict:
    """Run a strictly read-only integrity and consistency inspection over ChromaDB."""
    total_chunks = collection.count()
    if total_chunks == 0:
        return {
            "healthy": True,
            "total_documents": 0,
            "total_chunks": 0,
            "issues": [],
            "documents_checked": [],
        }

    records = collection.get(include=["metadatas"])
    ids = records.get("ids") or []
    metadatas = records.get("metadatas") or []

    issues: list[dict] = []
    docs_seen: dict[str, dict] = {}
    hash_to_doc_ids: dict[str, set[str]] = {}
    seen_chunk_ids: set[str] = set()

    for chunk_id, meta in zip(ids, metadatas):
        if chunk_id in seen_chunk_ids:
            issues.append(
                {
                    "type": "duplicate_chunk_id",
                    "chunk_id": chunk_id,
                    "detail": f"Duplicate chunk ID '{chunk_id}' detected.",
                }
            )
        seen_chunk_ids.add(chunk_id)

        if not meta or not isinstance(meta, dict):
            issues.append(
                {
                    "type": "missing_metadata",
                    "chunk_id": chunk_id,
                    "detail": f"Chunk '{chunk_id}' is missing metadata.",
                }
            )
            continue

        doc_id = meta.get("doc_id")
        doc_name = meta.get("document_name") or meta.get("source")
        doc_hash = meta.get("file_hash") or meta.get("doc_hash")
        page_num = meta.get("page_number")
        chunk_index = meta.get("chunk_index")

        if not doc_id or not isinstance(doc_id, str):
            issues.append(
                {
                    "type": "orphaned_chunk",
                    "chunk_id": chunk_id,
                    "detail": f"Orphaned chunk '{chunk_id}' has no valid doc_id.",
                }
            )
            continue

        if "_chunk_" in chunk_id:
            prefix_doc_id = chunk_id.split("_chunk_", 1)[0]
            if prefix_doc_id != doc_id:
                issues.append(
                    {
                        "type": "orphaned_chunk",
                        "doc_id": doc_id,
                        "chunk_id": chunk_id,
                        "detail": f"Chunk ID prefix '{prefix_doc_id}' does not match metadata doc_id '{doc_id}'.",
                    }
                )

        if not doc_name or not doc_hash:
            issues.append(
                {
                    "type": "missing_metadata",
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "detail": f"Chunk '{chunk_id}' under doc_id '{doc_id}' lacks document_name/source or hash.",
                }
            )

        if not isinstance(page_num, int) or isinstance(page_num, bool) or page_num < 1:
            issues.append(
                {
                    "type": "invalid_page_number",
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "detail": f"Chunk '{chunk_id}' has invalid page_number: {page_num!r}.",
                }
            )

        doc_entry = docs_seen.setdefault(
            doc_id,
            {
                "doc_id": doc_id,
                "document_name": doc_name,
                "file_hash": doc_hash,
                "source_path": meta.get("source_path"),
                "chunk_count": 0,
                "chunk_indices": [],
                "names_seen": set(),
                "hashes_seen": set(),
            },
        )
        doc_entry["chunk_count"] += 1
        if doc_name:
            doc_entry["names_seen"].add(doc_name)
        if doc_hash:
            doc_entry["hashes_seen"].add(doc_hash)
            hash_to_doc_ids.setdefault(doc_hash, set()).add(doc_id)

        if isinstance(chunk_index, int) and not isinstance(chunk_index, bool):
            if chunk_index in doc_entry["chunk_indices"]:
                issues.append(
                    {
                        "type": "duplicate_chunk_index",
                        "doc_id": doc_id,
                        "chunk_id": chunk_id,
                        "detail": f"Duplicate chunk_index {chunk_index} in doc_id '{doc_id}'.",
                    }
                )
            doc_entry["chunk_indices"].append(chunk_index)

    for doc_id, info in sorted(docs_seen.items()):
        if info["chunk_count"] == 0:
            issues.append(
                {
                    "type": "zero_chunk_document",
                    "doc_id": doc_id,
                    "detail": f"Document '{doc_id}' has 0 chunks.",
                }
            )
        if len(info["names_seen"]) > 1 or len(info["hashes_seen"]) > 1:
            issues.append(
                {
                    "type": "inconsistent_document_metadata",
                    "doc_id": doc_id,
                    "detail": (
                        f"doc_id '{doc_id}' contains conflicting metadata across chunks: "
                        f"names={sorted(info['names_seen'])}, hashes={sorted(info['hashes_seen'])}."
                    ),
                }
            )
        source_path = info.get("source_path")
        if source_path:
            resolved_path = resolve_stored_source_path(source_path)
            if resolved_path is None or not resolved_path.is_file():
                issues.append(
                    {
                        "type": "missing_source_file",
                        "doc_id": doc_id,
                        "detail": (
                            f"Original PDF for '{info['document_name']}' (doc_id={doc_id}) "
                            f"was not found at '{source_path}'."
                        ),
                    }
                )

    for file_hash, matching_doc_ids in hash_to_doc_ids.items():
        if len(matching_doc_ids) > 1:
            issues.append(
                {
                    "type": "duplicate_file_hash",
                    "file_hash": file_hash,
                    "doc_ids": sorted(matching_doc_ids),
                    "detail": (
                        f"Identical SHA-256 hash '{file_hash[:12]}...' appears under "
                        f"multiple doc_ids: {sorted(matching_doc_ids)}."
                    ),
                }
            )

    return {
        "healthy": len(issues) == 0,
        "total_documents": len(docs_seen),
        "total_chunks": total_chunks,
        "issues": issues,
        "documents_checked": list_indexed_documents(collection),
    }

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
    build_document_id,
    find_document_by_hash,
    sanitize_source_path,
    store_document_chunks,
)


def ingest_pdf(
    pdf_path: str,
    collection,
    model,
    chunk_size: int = DEFAULT_CONFIG.chunk_size,
    overlap: int = DEFAULT_CONFIG.chunk_overlap,
    max_file_size_mb: float | None = DEFAULT_CONFIG.max_pdf_size_mb,
    max_pages: int | None = DEFAULT_CONFIG.max_pdf_pages,
    batch_size: int = DEFAULT_CONFIG.embedding_batch_size,
    allow_duplicate_content: bool = False,
) -> dict:
    """Validate, extract, chunk, embed, and persist a single PDF into ChromaDB."""
    validated_path, size_bytes = validate_pdf_file(
        pdf_path,
        max_file_size_mb=max_file_size_mb,
        max_pages=max_pages,
    )
    source_name = validated_path.name
    safe_source_path = sanitize_source_path(str(validated_path), source_name)
    doc_hash = compute_file_hash(str(validated_path))

    existing = find_document_by_hash(collection, doc_hash)
    if existing is not None:
        same_doc = (
            existing.get("document_name") == source_name
            and existing.get("source_path") in (None, safe_source_path)
        )
        if same_doc:
            return {
                "status": "skipped",
                "doc_id": existing.get("doc_id")
                or build_document_id(safe_source_path, doc_hash),
                "document_name": source_name,
                "source": source_name,
                "doc_hash": doc_hash,
                "file_hash": doc_hash,
                "file_size_bytes": size_bytes,
                "chunks_indexed": 0,
                "pages_count": 0,
                "total_pages": 0,
                "empty_pages": [],
                "failed_pages": [],
                "extraction_method": None,
                "warnings": [],
                "error": None,
            }

        if not allow_duplicate_content:
            existing_name = existing.get("document_name") or "existing document"
            return {
                "status": "duplicate",
                "doc_id": existing.get("doc_id"),
                "document_name": source_name,
                "source": source_name,
                "duplicate_of": existing_name,
                "doc_hash": doc_hash,
                "file_hash": doc_hash,
                "file_size_bytes": size_bytes,
                "chunks_indexed": 0,
                "pages_count": 0,
                "total_pages": 0,
                "empty_pages": [],
                "failed_pages": [],
                "extraction_method": None,
                "warnings": [
                    f"Duplicate content matches already indexed '{existing_name}' (doc_id={existing.get('doc_id')})."
                ],
                "error": None,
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
        source=source_name,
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
        return {
            "status": "empty",
            "doc_id": build_document_id(safe_source_path, doc_hash),
            "document_name": source_name,
            "source": source_name,
            "doc_hash": doc_hash,
            "file_hash": doc_hash,
            "file_size_bytes": size_bytes,
            "chunks_indexed": 0,
            "pages_count": len(pages),
            "total_pages": extraction_report["total_pages"],
            "empty_pages": extraction_report["empty_pages"],
            "failed_pages": extraction_report["failed_pages"],
            "extraction_method": extraction_report["extraction_method"],
            "warnings": warnings,
            "error": None,
        }

    chunk_texts = [chunk["text"] for chunk in chunks]
    embeddings = generate_embeddings(chunk_texts, model, batch_size=batch_size)

    store_info = store_document_chunks(
        chunks=chunks,
        embeddings=embeddings,
        collection=collection,
        source=source_name,
        doc_hash=doc_hash,
        source_path=safe_source_path,
        file_size_bytes=size_bytes,
        total_pages=extraction_report["total_pages"],
        warnings=warnings,
    )

    return {
        "status": store_info["status"],
        "doc_id": store_info["doc_id"],
        "document_name": source_name,
        "source": source_name,
        "source_path": safe_source_path,
        "doc_hash": doc_hash,
        "file_hash": doc_hash,
        "file_size_bytes": size_bytes,
        "indexed_at": store_info.get("indexed_at"),
        "last_updated_at": store_info.get("last_updated_at"),
        "chunks_indexed": len(chunks) if store_info["stored"] else 0,
        "stale_removed": store_info["stale_removed"],
        "pages_count": len(pages),
        "total_pages": extraction_report["total_pages"],
        "empty_pages": extraction_report["empty_pages"],
        "failed_pages": extraction_report["failed_pages"],
        "extraction_method": extraction_report["extraction_method"],
        "warnings": warnings,
        "error": None,
    }


def ingest_pdfs(
    pdf_paths: list[str],
    collection,
    model,
    chunk_size: int = DEFAULT_CONFIG.chunk_size,
    overlap: int = DEFAULT_CONFIG.chunk_overlap,
    max_file_size_mb: float | None = DEFAULT_CONFIG.max_pdf_size_mb,
    max_pages: int | None = DEFAULT_CONFIG.max_pdf_pages,
    batch_size: int = DEFAULT_CONFIG.embedding_batch_size,
    allow_duplicate_content: bool = False,
) -> dict:
    """Ingest multiple PDFs independently, isolating failures per file."""
    if not pdf_paths:
        raise ValueError("Please provide at least one PDF path to ingest.")

    results: list[dict] = []
    counts = {
        "indexed": 0,
        "updated": 0,
        "skipped": 0,
        "duplicate": 0,
        "empty": 0,
        "failed": 0,
    }

    for pdf_path in pdf_paths:
        display_name = Path(str(pdf_path)).name or str(pdf_path)
        try:
            res = ingest_pdf(
                pdf_path=pdf_path,
                collection=collection,
                model=model,
                chunk_size=chunk_size,
                overlap=overlap,
                max_file_size_mb=max_file_size_mb,
                max_pages=max_pages,
                batch_size=batch_size,
                allow_duplicate_content=allow_duplicate_content,
            )
        except (FileNotFoundError, ValueError, RuntimeError, OSError) as error:
            res = {
                "status": "failed",
                "doc_id": None,
                "document_name": display_name,
                "source": display_name,
                "doc_hash": None,
                "file_hash": None,
                "chunks_indexed": 0,
                "pages_count": 0,
                "total_pages": 0,
                "empty_pages": [],
                "failed_pages": [],
                "extraction_method": None,
                "warnings": [],
                "error": str(error),
            }

        results.append(res)
        status_key = res["status"]
        counts[status_key] = counts.get(status_key, 0) + 1

    return {
        "results": results,
        "counts": counts,
        "has_failures": counts["failed"] > 0,
        "total_files": len(pdf_paths),
    }

import logging
import os
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool

from app.api.dependencies import BackendRuntime, get_runtime
from app.api.schemas.documents import (
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentSummary,
    DocumentSummaryResponse,
    DocumentUploadResponse,
)
from app.document_manager import (
    DocumentNotFoundError,
    delete_document,
    get_document_details,
    list_documents,
)
from app.ingestion import ingest_pdf
from app.pdf_reader import compute_file_hash
from app.summarization import (
    EmptyDocumentError,
    InvalidPDFError,
    SourcePDFMissingError,
    SummarizationLLMUnavailableError,
    SummarizationOutputError,
    SummarizationTimeoutError,
    call_ollama_chat,
    extract_pdf_for_summarization,
    resolve_document_pdf_path,
    summarize_pages,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/documents", tags=["documents"])

_STREAM_CHUNK_BYTES = 64 * 1024


def _sanitize_pdf_filename(raw_filename: str | None) -> str:
    """Validate and extract a safe PDF basename, blocking path traversal."""
    if not raw_filename or not raw_filename.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A PDF filename is required.",
        )

    cleaned = raw_filename.strip()
    if "\x00" in cleaned or "/" in cleaned or "\\" in cleaned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename: path separators and control characters are not allowed.",
        )

    safe_name = Path(cleaned).name
    if safe_name in {".", ".."} or safe_name.startswith("."):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid PDF filename.",
        )

    if Path(safe_name).suffix.lower() != ".pdf" or not Path(safe_name).stem:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only '.pdf' files are accepted.",
        )

    return safe_name


def _cleanup_path(file_path: Path | None, created_dir: Path | None = None) -> None:
    """Remove temporary or failed upload files and any empty staging subdirectory."""
    if file_path is not None and file_path.exists():
        try:
            file_path.unlink()
        except OSError:
            logger.warning("Failed to remove temporary file '%s'.", file_path.name)
    if created_dir is not None and created_dir.exists():
        try:
            if not any(created_dir.iterdir()):
                created_dir.rmdir()
        except OSError:
            pass


def _ingest_staged_upload(
    runtime: BackendRuntime,
    temp_path: Path,
    safe_name: str,
) -> DocumentUploadResponse:
    """Persist validated PDF upload safely into upload_dir and run ingestion under lock."""
    if runtime.embedding_model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Embedding model is not loaded.",
        )

    file_hash = compute_file_hash(str(temp_path))
    created_path: Path | None = None
    created_dir: Path | None = None

    with runtime.store_lock:
        runtime.upload_dir.mkdir(parents=True, exist_ok=True)
        direct_target = runtime.upload_dir / safe_name

        if direct_target.exists():
            existing_disk_hash = compute_file_hash(str(direct_target))
            if existing_disk_hash == file_hash:
                target_path = direct_target
                _cleanup_path(temp_path)
            else:
                subdir = runtime.upload_dir / file_hash[:12]
                subdir.mkdir(parents=True, exist_ok=True)
                target_path = subdir / safe_name
                shutil.move(str(temp_path), str(target_path))
                created_path = target_path
                created_dir = subdir
        else:
            shutil.move(str(temp_path), str(direct_target))
            target_path = direct_target
            created_path = target_path

        try:
            result = ingest_pdf(
                pdf_path=str(target_path),
                collection=runtime.collection,
                model=runtime.embedding_model,
                chunk_size=runtime.config.chunk_size,
                overlap=runtime.config.chunk_overlap,
                max_file_size_mb=runtime.config.max_pdf_size_mb,
                max_pages=runtime.config.max_pdf_pages,
                batch_size=runtime.config.embedding_batch_size,
            )
        except ValueError as exc:
            _cleanup_path(created_path, created_dir)
            status_code = (
                status.HTTP_422_UNPROCESSABLE_CONTENT
                if "no extractable text" in str(exc).lower()
                else status.HTTP_400_BAD_REQUEST
            )
            raise HTTPException(
                status_code=status_code,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            _cleanup_path(created_path, created_dir)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to process PDF '{safe_name}'.",
            ) from exc

        ingest_status = result["status"]

        if ingest_status == "empty":
            _cleanup_path(created_path, created_dir)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"PDF '{safe_name}' contains no extractable text.",
            )

        if ingest_status == "duplicate":
            _cleanup_path(created_path, created_dir)
            duplicate_doc_id = str(result.get("doc_id") or "")
            existing_pages = 0
            existing_chunks = 0
            if duplicate_doc_id:
                try:
                    existing_details = get_document_details(
                        runtime.collection, duplicate_doc_id
                    )
                    existing_pages = int(existing_details.get("page_count") or 0)
                    existing_chunks = int(existing_details.get("chunk_count") or 0)
                except DocumentNotFoundError:
                    pass
            duplicate_of = result.get("duplicate_of")
            return DocumentUploadResponse(
                document_id=duplicate_doc_id,
                document_name=str(duplicate_of or safe_name),
                status="duplicate",
                page_count=existing_pages,
                chunk_count=existing_chunks,
                duplicate_of=duplicate_of,
                warnings=list(result.get("warnings") or []),
                message=(
                    f"Duplicate content matches already indexed document '{duplicate_of}'."
                ),
            )

        if ingest_status == "skipped":
            doc_id = str(result["doc_id"])
            page_count = 0
            chunk_count = 0
            try:
                existing_details = get_document_details(runtime.collection, doc_id)
                page_count = int(existing_details.get("page_count") or 0)
                chunk_count = int(existing_details.get("chunk_count") or 0)
            except DocumentNotFoundError:
                pass
            return DocumentUploadResponse(
                document_id=doc_id,
                document_name=safe_name,
                status="skipped",
                page_count=page_count,
                chunk_count=chunk_count,
                warnings=list(result.get("warnings") or []),
                message=f"'{safe_name}' is already indexed and unchanged.",
            )

        runtime.invalidate_bm25()
        return DocumentUploadResponse(
            document_id=str(result["doc_id"]),
            document_name=safe_name,
            status=ingest_status,
            page_count=int(result.get("total_pages") or result.get("pages_count") or 0),
            chunk_count=int(result.get("chunks_indexed") or 0),
            warnings=list(result.get("warnings") or []),
            message=(
                f"'{safe_name}' indexed successfully ({result.get('chunks_indexed', 0)} chunks)."
                if ingest_status == "indexed"
                else f"'{safe_name}' updated successfully ({result.get('chunks_indexed', 0)} chunks)."
            ),
        )


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_200_OK,
)
async def upload_document(
    file: UploadFile = File(...),
    runtime: BackendRuntime = Depends(get_runtime),
) -> DocumentUploadResponse:
    """Upload and index a PDF file while enforcing validation, limits, and duplicate checks."""
    safe_name = _sanitize_pdf_filename(file.filename)
    max_bytes = int(runtime.config.max_pdf_size_mb * 1024 * 1024)

    runtime.upload_dir.mkdir(parents=True, exist_ok=True)
    fd, raw_temp_path = tempfile.mkstemp(
        prefix=".upload_", suffix=".pdf", dir=str(runtime.upload_dir)
    )
    os.close(fd)
    temp_path = Path(raw_temp_path)

    try:
        total_bytes = 0
        header_buf = bytearray()
        with temp_path.open("wb") as handle:
            while True:
                chunk = await file.read(_STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=(
                            f"PDF '{safe_name}' exceeds configured limit of "
                            f"{runtime.config.max_pdf_size_mb:.1f} MB."
                        ),
                    )
                if len(header_buf) < 1024:
                    header_buf.extend(chunk[: 1024 - len(header_buf)])
                handle.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded PDF '{safe_name}' is empty (0 bytes).",
            )
        if b"%PDF-" not in bytes(header_buf):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid or corrupted PDF '{safe_name}': missing %PDF- header.",
            )

        return await run_in_threadpool(
            _ingest_staged_upload, runtime, temp_path, safe_name
        )
    finally:
        await file.close()
        _cleanup_path(temp_path)


def _list_docs_sync(runtime: BackendRuntime) -> DocumentListResponse:
    with runtime.store_lock:
        docs = list_documents(runtime.collection)
    summaries = [
        DocumentSummary(
            document_id=doc["doc_id"],
            document_name=doc["document_name"],
            page_count=int(doc.get("page_count") or 0),
            chunk_count=int(doc.get("chunk_count") or 0),
            file_size_bytes=doc.get("file_size_bytes"),
            indexed_at=doc.get("indexed_at"),
            last_updated_at=doc.get("last_updated_at"),
            status=doc.get("status") or "indexed",
        )
        for doc in docs
    ]
    return DocumentListResponse(documents=summaries, total=len(summaries))


@router.get("", response_model=DocumentListResponse)
async def get_documents(
    runtime: BackendRuntime = Depends(get_runtime),
) -> DocumentListResponse:
    """List all indexed PDF documents."""
    return await run_in_threadpool(_list_docs_sync, runtime)


def _get_doc_details_sync(
    runtime: BackendRuntime, doc_id: str
) -> DocumentDetailResponse:
    with runtime.store_lock:
        details = get_document_details(runtime.collection, doc_id)
    return DocumentDetailResponse(
        document_id=details["doc_id"],
        document_name=details["document_name"],
        file_hash=details["file_hash"],
        page_count=int(details.get("page_count") or 0),
        extracted_page_count=int(details.get("extracted_page_count") or 0),
        chunk_count=int(details.get("chunk_count") or 0),
        file_size_bytes=details.get("file_size_bytes"),
        indexed_at=details.get("indexed_at"),
        last_updated_at=details.get("last_updated_at"),
        status=details.get("status") or "indexed",
        source_available=bool(details.get("source_exists")),
        extraction_warnings=list(details.get("extraction_warnings") or []),
    )


@router.get("/{doc_id}", response_model=DocumentDetailResponse)
async def get_document(
    doc_id: str,
    runtime: BackendRuntime = Depends(get_runtime),
) -> DocumentDetailResponse:
    """Return metadata details for a single indexed document."""
    try:
        return await run_in_threadpool(_get_doc_details_sync, runtime, doc_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc


def _summarize_doc_sync(
    runtime: BackendRuntime, doc_id: str
) -> DocumentSummaryResponse:
    with runtime.store_lock:
        details, pdf_path = resolve_document_pdf_path(runtime.collection, doc_id)

    extraction = extract_pdf_for_summarization(
        pdf_path,
        max_file_size_mb=runtime.config.max_pdf_size_mb,
        max_pages=runtime.config.max_pdf_pages,
    )

    llm_fn = runtime.summary_llm_fn or (
        lambda msgs: call_ollama_chat(
            msgs,
            ollama_url=runtime.config.ollama_url,
            model_name=runtime.config.ollama_model,
            timeout=runtime.config.ollama_timeout,
            temperature=runtime.config.ollama_temperature,
        )
    )

    result = summarize_pages(
        extraction["pages"],
        document_name=details["document_name"],
        doc_id=details["doc_id"],
        llm_fn=llm_fn,
    )
    return DocumentSummaryResponse(**result)


@router.post("/{doc_id}/summary", response_model=DocumentSummaryResponse)
async def summarize_document_endpoint(
    doc_id: str,
    runtime: BackendRuntime = Depends(get_runtime),
) -> DocumentSummaryResponse:
    """Generate a full-document structured summary for an indexed PDF."""
    try:
        return await run_in_threadpool(_summarize_doc_sync, runtime, doc_id)
    except ValueError as exc:
        if isinstance(exc, (EmptyDocumentError, InvalidPDFError)):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except (DocumentNotFoundError, SourcePDFMissingError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except SummarizationTimeoutError as exc:
        logger.warning("Summarization timed out for doc_id=%s: %s", doc_id, exc)
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Summarization timed out while waiting for the local LLM.",
        ) from exc
    except SummarizationLLMUnavailableError as exc:
        logger.warning("Ollama unavailable during summarization: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Local LLM service (Ollama) is unavailable.",
        ) from exc
    except SummarizationOutputError as exc:
        logger.warning("Malformed summary output for doc_id=%s: %s", doc_id, exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The local LLM returned an invalid summary format. Please try again.",
        ) from exc


def _delete_doc_sync(
    runtime: BackendRuntime, doc_id: str
) -> DocumentDeleteResponse:
    with runtime.store_lock:
        result = delete_document(runtime.collection, doc_id)
        if not result.get("deleted"):
            raise DocumentNotFoundError(f"Document '{doc_id}' not found.")
        runtime.invalidate_bm25()

    return DocumentDeleteResponse(
        deleted=True,
        status=str(result["status"]),
        document_id=str(result["doc_id"]),
        document_name=result.get("document_name"),
        chunks_deleted=int(result["chunks_deleted"]),
        message=(
            f"Deleted '{result.get('document_name')}' "
            f"({result['chunks_deleted']} chunks removed from vector store)."
        ),
    )


@router.delete("/{doc_id}", response_model=DocumentDeleteResponse)
async def remove_document(
    doc_id: str,
    runtime: BackendRuntime = Depends(get_runtime),
) -> DocumentDeleteResponse:
    """Delete a document's vector records from ChromaDB without deleting unrelated docs."""
    try:
        return await run_in_threadpool(_delete_doc_sync, runtime, doc_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc


def _summarize_doc_sync(
    runtime: BackendRuntime, doc_id: str
) -> DocumentSummaryResponse:
    with runtime.store_lock:
        details, pdf_path = resolve_document_pdf_path(runtime.collection, doc_id)

    extraction = extract_pdf_for_summarization(
        pdf_path,
        max_file_size_mb=runtime.config.max_pdf_size_mb,
        max_pages=runtime.config.max_pdf_pages,
    )

    llm_fn = runtime.summary_llm_fn or (
        lambda msgs: call_ollama_chat(
            msgs,
            ollama_url=runtime.config.ollama_url,
            model_name=runtime.config.ollama_model,
            timeout=runtime.config.ollama_timeout,
            temperature=runtime.config.ollama_temperature,
        )
    )

    result = summarize_pages(
        extraction["pages"],
        document_name=details["document_name"],
        doc_id=details["doc_id"],
        llm_fn=llm_fn,
    )
    return DocumentSummaryResponse(**result)


@router.post("/{doc_id}/summary", response_model=DocumentSummaryResponse)
async def summarize_document_endpoint(
    doc_id: str,
    runtime: BackendRuntime = Depends(get_runtime),
) -> DocumentSummaryResponse:
    """Generate a full-document structured summary for an indexed PDF."""
    try:
        return await run_in_threadpool(_summarize_doc_sync, runtime, doc_id)
    except ValueError as exc:
        if isinstance(exc, (EmptyDocumentError, InvalidPDFError)):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except (DocumentNotFoundError, SourcePDFMissingError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except SummarizationTimeoutError as exc:
        logger.warning("Summarization timed out for doc_id=%s: %s", doc_id, exc)
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Summarization timed out while waiting for the local LLM.",
        ) from exc
    except SummarizationLLMUnavailableError as exc:
        logger.warning("Ollama unavailable during summarization: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Local LLM service (Ollama) is unavailable.",
        ) from exc
    except SummarizationOutputError as exc:
        logger.warning("Malformed summary output for doc_id=%s: %s", doc_id, exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The local LLM returned an invalid summary format. Please try again.",
        ) from exc

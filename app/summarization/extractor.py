import logging
from pathlib import Path

from app.config import DEFAULT_CONFIG
from app.document_manager import get_document_details
from app.pdf_reader import extract_document_with_report
from app.vector_store import resolve_stored_source_path

logger = logging.getLogger(__name__)


class SourcePDFMissingError(FileNotFoundError):
    """Raised when the original PDF file for an indexed document cannot be found."""


class EmptyDocumentError(ValueError):
    """Raised when an extracted PDF contains no usable text."""


class InvalidPDFError(ValueError):
    """Raised when a PDF is corrupted, encrypted, or violates validation limits."""


def resolve_document_pdf_path(collection, doc_id: str) -> tuple[dict, Path]:
    """Resolve and verify the original PDF path for a stored document ID."""
    details = get_document_details(collection, doc_id)
    doc_name = details.get("document_name") or "document.pdf"
    resolved_path = resolve_stored_source_path(details.get("source_path"))

    if resolved_path is None or not resolved_path.is_file():
        raise SourcePDFMissingError(
            f"Original PDF for '{doc_name}' is missing or unavailable."
        )

    return details, resolved_path


def extract_pdf_for_summarization(
    file_path: str | Path,
    *,
    max_file_size_mb: float | None = DEFAULT_CONFIG.max_pdf_size_mb,
    max_pages: int | None = DEFAULT_CONFIG.max_pdf_pages,
) -> dict:
    """Extract ordered pages and diagnostics for full-document summarization."""
    try:
        report = extract_document_with_report(
            str(file_path),
            max_file_size_mb=max_file_size_mb,
            max_pages=max_pages,
        )
    except FileNotFoundError as exc:
        doc_name = Path(str(file_path)).name or "document.pdf"
        raise SourcePDFMissingError(
            f"Original PDF for '{doc_name}' is missing or unavailable."
        ) from exc
    except ValueError as exc:
        message = str(exc)
        if "no extractable text" in message.lower() or "0 pages" in message.lower():
            raise EmptyDocumentError(message) from exc
        raise InvalidPDFError(message) from exc

    pages = sorted(
        (p for p in (report.get("pages") or []) if (p.get("text") or "").strip()),
        key=lambda p: int(p["page_number"]),
    )
    if not pages:
        raise EmptyDocumentError(
            "No extractable text found in the PDF. The document may require OCR."
        )

    valid_page_numbers = [int(p["page_number"]) for p in pages]
    return {
        "document_name": report["source"],
        "total_pages": int(report["total_pages"]),
        "pages": pages,
        "valid_page_numbers": valid_page_numbers,
        "empty_pages": list(report.get("empty_pages") or []),
        "failed_pages": list(report.get("failed_pages") or []),
        "extraction_method": report.get("extraction_method", "pymupdf"),
    }

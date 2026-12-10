import hashlib
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError


def compute_file_hash(file_path: str) -> str:
    """Compute a deterministic SHA-256 hash for a PDF file."""
    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path.resolve()}"
        )

    hasher = hashlib.sha256()
    with pdf_path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            hasher.update(block)

    return hasher.hexdigest()


def extract_pages_from_pdf(file_path: str) -> list[dict]:
    """Extract text from a PDF while preserving page numbers and source metadata."""
    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path.resolve()}"
        )

    if not pdf_path.is_file():
        raise ValueError(f"Path is not a file: {pdf_path.resolve()}")

    try:
        reader = PdfReader(str(pdf_path))
    except PdfReadError as error:
        raise ValueError(
            f"Invalid or corrupted PDF file '{pdf_path.name}': {error}"
        ) from error

    if reader.is_encrypted:
        raise ValueError(
            f"PDF file '{pdf_path.name}' is encrypted and cannot be read."
        )

    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()

        if page_text:
            extracted_pages.append(
                {
                    "page_number": page_number,
                    "text": page_text,
                    "source": pdf_path.name,
                }
            )

    if not extracted_pages:
        raise ValueError(
            "No extractable text found in the PDF. "
            "The document may require OCR."
        )

    return extracted_pages
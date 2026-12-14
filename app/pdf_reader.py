import hashlib
import logging
import re
from pathlib import Path

import pymupdf
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _sanitize_extracted_text(text: str) -> str:
    """Strip unsafe NUL/control bytes from PDF text while preserving tabs, newlines, and Unicode."""
    return _CONTROL_CHAR_RE.sub("", text)


def validate_pdf_file(
    file_path: str,
    max_file_size_mb: float | None = DEFAULT_CONFIG.max_pdf_size_mb,
    max_pages: int | None = DEFAULT_CONFIG.max_pdf_pages,
) -> tuple[Path, int]:
    """Validate path, extension, non-zero file size, size limit, and PDF magic header.

    Returns (Path object, size_in_bytes). Never exposes full host user paths in errors.
    """
    if not isinstance(file_path, str) or not file_path.strip():
        raise ValueError("Invalid PDF path: path cannot be empty.")
    if max_file_size_mb is not None and max_file_size_mb <= 0:
        raise ValueError("max_file_size_mb must be greater than 0.")
    if max_pages is not None and max_pages <= 0:
        raise ValueError("max_pages must be greater than 0.")

    pdf_path = Path(file_path.strip())
    display_name = pdf_path.name or file_path.strip()

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: '{display_name}'.")

    if not pdf_path.is_file():
        raise ValueError(f"Path is not a file: '{display_name}'.")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(
            f"Unsupported file type for '{display_name}': only '.pdf' files are accepted."
        )

    size_bytes = pdf_path.stat().st_size
    if size_bytes == 0:
        raise ValueError(f"PDF file '{display_name}' is empty (0 bytes).")

    if max_file_size_mb is not None:
        max_bytes = int(max_file_size_mb * 1024 * 1024)
        if size_bytes > max_bytes:
            raise ValueError(
                f"PDF file '{display_name}' ({size_bytes / (1024 * 1024):.2f} MB) "
                f"exceeds configured limit of {max_file_size_mb:.1f} MB."
            )

    with pdf_path.open("rb") as handle:
        header = handle.read(1024)
    if b"%PDF-" not in header:
        raise ValueError(
            f"Invalid or corrupted PDF file '{display_name}': missing %PDF- header."
        )

    return pdf_path, size_bytes


def compute_file_hash(file_path: str) -> str:
    """Compute a deterministic SHA-256 hash for a PDF file."""
    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: '{pdf_path.name or file_path}'."
        )
    if not pdf_path.is_file():
        raise ValueError(f"Path is not a file: '{pdf_path.name or file_path}'.")

    hasher = hashlib.sha256()
    with pdf_path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            hasher.update(block)

    return hasher.hexdigest()


def _clean_cell_text(value: str | None) -> str:
    """Normalize table cell text for single-line Markdown table rendering."""
    if not value:
        return ""
    cleaned = re.sub(r"\s+", " ", str(value)).strip()
    return cleaned.replace("|", "\\|")


def _rect_intersection_ratio(
    block_bbox: tuple[float, float, float, float],
    table_bbox: tuple[float, float, float, float],
) -> float:
    """Return fraction of block_bbox area overlapped by table_bbox."""
    bx0, by0, bx1, by1 = block_bbox
    tx0, ty0, tx1, ty1 = table_bbox

    ix0 = max(bx0, tx0 - 2.0)
    iy0 = max(by0, ty0 - 2.0)
    ix1 = min(bx1, tx1 + 2.0)
    iy1 = min(by1, ty1 + 2.0)

    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0

    block_area = max((bx1 - bx0) * (by1 - by0), 1e-6)
    inter_area = (ix1 - ix0) * (iy1 - iy0)
    return inter_area / block_area


def _is_block_in_tables(
    block_bbox: tuple[float, float, float, float],
    table_bboxes: list[tuple[float, float, float, float]],
) -> bool:
    """Return True if a text block substantially overlaps any extracted table bbox."""
    cx = (block_bbox[0] + block_bbox[2]) / 2.0
    cy = (block_bbox[1] + block_bbox[3]) / 2.0

    for tb in table_bboxes:
        if (tb[0] - 2.0 <= cx <= tb[2] + 2.0) and (tb[1] - 2.0 <= cy <= tb[3] + 2.0):
            return True
        if _rect_intersection_ratio(block_bbox, tb) >= 0.45:
            return True
    return False


def _coalesce_disjoint_sparse_columns(rows: list[list[str]]) -> list[list[str]]:
    """Coalesce adjacent columns when they are strictly disjoint and one is sparse (<= 1 cell)."""
    if not rows:
        return rows

    col_count = max(len(r) for r in rows)
    padded = [r + [""] * (col_count - len(r)) for r in rows]

    changed = True
    while changed and col_count > 1:
        changed = False
        for c in range(col_count - 1):
            col_a = [r[c] for r in padded]
            col_b = [r[c + 1] for r in padded]
            non_empty_a = sum(1 for v in col_a if v)
            non_empty_b = sum(1 for v in col_b if v)

            disjoint = all(not (a and b) for a, b in zip(col_a, col_b))
            if disjoint and (non_empty_a <= 1 or non_empty_b <= 1):
                for r in padded:
                    r[c] = r[c] or r[c + 1]
                    del r[c + 1]
                col_count -= 1
                changed = True
                break

    # Drop any remaining 100%-empty columns.
    keep_cols = [
        c for c in range(col_count) if any(r[c] for r in padded)
    ]
    if not keep_cols:
        return []
    return [[r[c] for c in keep_cols] for r in padded]


def _extract_table_rows(table) -> list[list[str]]:
    """Extract normalized table rows while preserving merged cells and row alignment."""
    raw_rows = table.extract()
    if not raw_rows:
        return []

    rows_meta = getattr(table, "rows", None) or []
    cleaned_rows: list[list[str]] = [
        [_clean_cell_text(cell) for cell in row] for row in raw_rows
    ]

    if len(rows_meta) == len(cleaned_rows):
        row_bboxes = [r.bbox for r in rows_meta]
        cell_boxes_grid = [list(r.cells) for r in rows_meta]

        # Step 1: Merge staggered split-border micro-rows (disjoint non-empty cells).
        merged_rows: list[list[str]] = []
        merged_raw_rows: list[list] = []
        merged_row_bboxes: list[tuple[float, float, float, float]] = []
        merged_cell_boxes: list[list] = []

        idx = 0
        while idx < len(cleaned_rows):
            curr = list(cleaned_rows[idx])
            curr_raw = list(raw_rows[idx])
            curr_bbox = row_bboxes[idx]
            curr_cells = list(cell_boxes_grid[idx])

            if idx + 1 < len(cleaned_rows):
                nxt = cleaned_rows[idx + 1]
                curr_height = curr_bbox[3] - curr_bbox[1]
                nxt_mid_y = (row_bboxes[idx + 1][1] + row_bboxes[idx + 1][3]) / 2.0
                disjoint = all(not (a and b) for a, b in zip(curr, nxt))
                spans_into_next = any(
                    box is not None and box[3] + 1.0 >= nxt_mid_y
                    for val, box in zip(curr, curr_cells)
                    if val
                )
                if disjoint and (curr_height <= 10.0 or spans_into_next):
                    nxt_raw = raw_rows[idx + 1]
                    nxt_bbox = row_bboxes[idx + 1]
                    nxt_cells = cell_boxes_grid[idx + 1]
                    combined = [a or b for a, b in zip(curr, nxt)]
                    combined_raw = [
                        a if a is not None and str(a).strip() else b
                        for a, b in zip(curr_raw, nxt_raw)
                    ]
                    combined_cells = [
                        a if val_a else b
                        for val_a, a, b in zip(curr, curr_cells, nxt_cells)
                    ]
                    combined_bbox = (
                        min(curr_bbox[0], nxt_bbox[0]),
                        min(curr_bbox[1], nxt_bbox[1]),
                        max(curr_bbox[2], nxt_bbox[2]),
                        max(curr_bbox[3], nxt_bbox[3]),
                    )
                    merged_rows.append(combined)
                    merged_raw_rows.append(combined_raw)
                    merged_row_bboxes.append(combined_bbox)
                    merged_cell_boxes.append(combined_cells)
                    idx += 2
                    continue

            merged_rows.append(curr)
            merged_raw_rows.append(curr_raw)
            merged_row_bboxes.append(curr_bbox)
            merged_cell_boxes.append(curr_cells)
            idx += 1

        # Drop completely empty rows while keeping metadata aligned.
        kept_indices = [
            i for i, row in enumerate(merged_rows) if any(cell for cell in row)
        ]
        cleaned_rows = [merged_rows[i] for i in kept_indices]
        raw_rows = [merged_raw_rows[i] for i in kept_indices]
        row_bboxes = [merged_row_bboxes[i] for i in kept_indices]
        cell_boxes_grid = [merged_cell_boxes[i] for i in kept_indices]

        # Step 2: Resolve genuine multi-row vertically merged cells using bbox geometry.
        col_count = max((len(r) for r in cleaned_rows), default=0)
        span_counts: dict[tuple[int, int], int] = {}
        span_owner: dict[tuple[int, int], tuple[int, int]] = {}

        for r_idx, row in enumerate(cleaned_rows):
            row_mid_y = (row_bboxes[r_idx][1] + row_bboxes[r_idx][3]) / 2.0
            for c_idx in range(min(col_count, len(row))):
                if raw_rows[r_idx][c_idx] is not None:
                    continue

                for prev_r in range(r_idx - 1, -1, -1):
                    if c_idx >= len(cell_boxes_grid[prev_r]):
                        continue
                    prev_box = cell_boxes_grid[prev_r][c_idx]
                    prev_text = cleaned_rows[prev_r][c_idx]
                    if prev_box is None or not prev_text:
                        continue
                    if prev_box[1] - 1.0 <= row_mid_y <= prev_box[3] + 1.0:
                        span_owner[(r_idx, c_idx)] = (prev_r, c_idx)
                        span_counts[(prev_r, c_idx)] = (
                            span_counts.get((prev_r, c_idx), 1) + 1
                        )
                        break

        for (r_idx, c_idx), owner in span_owner.items():
            owner_r, owner_c = owner
            base_val = cleaned_rows[owner_r][owner_c]
            if c_idx > 0 and span_counts.get(owner, 1) > 1:
                if not base_val.endswith("(birleşik hücre)"):
                    cleaned_rows[owner_r][owner_c] = f"{base_val} (birleşik hücre)"
                cleaned_rows[r_idx][c_idx] = cleaned_rows[owner_r][owner_c]
            else:
                cleaned_rows[r_idx][c_idx] = base_val

    non_empty_rows = [row for row in cleaned_rows if any(cell for cell in row)]
    return _coalesce_disjoint_sparse_columns(non_empty_rows)


def _format_table_as_markdown(table) -> str:
    """Convert a PyMuPDF table object into a readable Markdown table block."""
    rows = _extract_table_rows(table)
    if not rows:
        return ""

    col_count = max(len(r) for r in rows)
    normalized = [r + [""] * (col_count - len(r)) for r in rows]

    lines = ["[TABLO]"]
    header = normalized[0]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * col_count) + " |")

    for row in normalized[1:]:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def _extract_page_with_pymupdf(page) -> tuple[str, int]:
    """Extract ordered text and structured Markdown tables from a single PyMuPDF page."""
    tables = page.find_tables().tables if hasattr(page, "find_tables") else []
    table_entries: list[tuple[float, str]] = []
    table_bboxes: list[tuple[float, float, float, float]] = []

    for table in tables:
        md_table = _format_table_as_markdown(table)
        if md_table:
            table_bboxes.append(tuple(table.bbox))
            table_entries.append((float(table.bbox[1]), md_table))

    text_entries: list[tuple[float, str]] = []
    for block in page.get_text("blocks"):
        # block format: (x0, y0, x1, y1, text, block_no, block_type)
        if len(block) < 7 or block[6] != 0:
            continue
        bbox = (float(block[0]), float(block[1]), float(block[2]), float(block[3]))
        block_text = block[4].strip()
        if not block_text:
            continue
        if table_bboxes and _is_block_in_tables(bbox, table_bboxes):
            continue
        text_entries.append((bbox[1], block_text))

    combined = sorted(text_entries + table_entries, key=lambda item: item[0])
    page_text = _sanitize_extracted_text(
        "\n\n".join(item[1] for item in combined if item[1]).strip()
    )
    return page_text, len(table_entries)


def _extract_with_pypdf(
    pdf_path: Path,
    max_pages: int | None = DEFAULT_CONFIG.max_pdf_pages,
) -> dict:
    """Fallback PDF extraction using pypdf when PyMuPDF fails or cannot read pages."""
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

    total_pages = len(reader.pages)
    if total_pages == 0:
        raise ValueError(f"PDF file '{pdf_path.name}' has 0 pages.")
    if max_pages is not None and total_pages > max_pages:
        raise ValueError(
            f"PDF file '{pdf_path.name}' has {total_pages} pages, "
            f"exceeding the configured limit of {max_pages} pages."
        )

    extracted_pages: list[dict] = []
    empty_pages: list[int] = []
    failed_pages: list[dict] = []

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            page_text = _sanitize_extracted_text((page.extract_text() or "").strip())
        except Exception as error:
            failed_pages.append({"page_number": page_number, "error": str(error)})
            continue

        if page_text:
            extracted_pages.append(
                {
                    "page_number": page_number,
                    "text": page_text,
                    "source": pdf_path.name,
                    "tables_count": 0,
                    "has_tables": False,
                    "extraction_method": "pypdf_fallback",
                }
            )
        else:
            empty_pages.append(page_number)

    return {
        "source": pdf_path.name,
        "source_path": pdf_path.name,
        "total_pages": total_pages,
        "pages": extracted_pages,
        "empty_pages": empty_pages,
        "failed_pages": failed_pages,
        "extraction_method": "pypdf_fallback",
    }


def extract_document_with_report(
    file_path: str,
    max_file_size_mb: float | None = DEFAULT_CONFIG.max_pdf_size_mb,
    max_pages: int | None = DEFAULT_CONFIG.max_pdf_pages,
) -> dict:
    """Validate and extract PDF text/tables with PyMuPDF and fall back safely to pypdf.

    Returns extracted page records along with empty/failed page diagnostics.
    """
    pdf_path, size_bytes = validate_pdf_file(
        file_path,
        max_file_size_mb=max_file_size_mb,
        max_pages=max_pages,
    )

    extracted_pages: list[dict] = []
    empty_pages: list[int] = []
    failed_pages: list[dict] = []
    total_pages = 0
    used_fallback = False

    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception as pymupdf_error:
        logger.warning(
            "PyMuPDF failed to open '%s' (%s); falling back to pypdf.",
            pdf_path.name,
            pymupdf_error,
        )
        report = _extract_with_pypdf(pdf_path, max_pages=max_pages)
        report["file_size_bytes"] = size_bytes
        if not report["pages"]:
            raise ValueError(
                "No extractable text found in the PDF. "
                "The document may require OCR."
            )
        return report

    try:
        if doc.is_encrypted:
            raise ValueError(
                f"PDF file '{pdf_path.name}' is encrypted and cannot be read."
            )

        total_pages = len(doc)
        if total_pages == 0:
            raise ValueError(f"PDF file '{pdf_path.name}' has 0 pages.")
        if max_pages is not None and total_pages > max_pages:
            raise ValueError(
                f"PDF file '{pdf_path.name}' has {total_pages} pages, "
                f"exceeding the configured limit of {max_pages} pages."
            )

        for page_number, page in enumerate(doc, start=1):
            try:
                page_text, tables_count = _extract_page_with_pymupdf(page)
            except Exception as page_error:
                logger.warning(
                    "PyMuPDF failed on page %d of '%s': %s",
                    page_number,
                    pdf_path.name,
                    page_error,
                )
                failed_pages.append(
                    {"page_number": page_number, "error": str(page_error)}
                )
                continue

            if page_text:
                extracted_pages.append(
                    {
                        "page_number": page_number,
                        "text": page_text,
                        "source": pdf_path.name,
                        "tables_count": tables_count,
                        "has_tables": tables_count > 0,
                        "extraction_method": "pymupdf",
                    }
                )
            else:
                empty_pages.append(page_number)
    finally:
        doc.close()

    # If PyMuPDF produced no text at all (e.g. page-level parsing edge cases), try pypdf fallback.
    if not extracted_pages:
        try:
            fallback_report = _extract_with_pypdf(pdf_path, max_pages=max_pages)
            if fallback_report["pages"]:
                fallback_report["file_size_bytes"] = size_bytes
                return fallback_report
        except ValueError:
            pass

        raise ValueError(
            "No extractable text found in the PDF. "
            "The document may require OCR."
        )

    if empty_pages:
        logger.warning(
            "Empty/unextractable pages in '%s': %s",
            pdf_path.name,
            empty_pages,
        )
    if failed_pages:
        logger.warning(
            "Failed pages in '%s': %s",
            pdf_path.name,
            failed_pages,
        )

    return {
        "source": pdf_path.name,
        "source_path": pdf_path.name,
        "file_size_bytes": size_bytes,
        "total_pages": total_pages,
        "pages": extracted_pages,
        "empty_pages": empty_pages,
        "failed_pages": failed_pages,
        "extraction_method": "pypdf_fallback" if used_fallback else "pymupdf",
    }


def extract_pages_from_pdf(
    file_path: str,
    max_file_size_mb: float | None = DEFAULT_CONFIG.max_pdf_size_mb,
    max_pages: int | None = DEFAULT_CONFIG.max_pdf_pages,
) -> list[dict]:
    """Extract text and structured tables from a PDF while preserving page numbers."""
    report = extract_document_with_report(
        file_path,
        max_file_size_mb=max_file_size_mb,
        max_pages=max_pages,
    )
    return report["pages"]
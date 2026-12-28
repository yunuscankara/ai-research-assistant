from dataclasses import dataclass

from app.chunker import _split_long_unit_by_words, _split_sentences_turkish


@dataclass(frozen=True)
class SummarySectionChunk:
    """A contiguous, page-tracked section of extracted PDF text for summarization."""

    section_index: int
    text: str
    page_numbers: list[int]
    char_count: int


def _split_oversized_page_text(page_text: str, max_body_chars: int) -> list[str]:
    """Split a single oversized page along paragraph and sentence boundaries."""
    paragraphs = [p.strip() for p in page_text.split("\n\n") if p.strip()]
    segments: list[str] = []

    for para in paragraphs:
        if len(para) <= max_body_chars:
            segments.append(para)
            continue
        sentences = _split_sentences_turkish(para)
        for sent in sentences:
            if len(sent) <= max_body_chars:
                segments.append(sent)
            else:
                segments.extend(_split_long_unit_by_words(sent, max_body_chars))

    grouped: list[str] = []
    current = ""
    for seg in segments:
        candidate = f"{current}\n\n{seg}" if current else seg
        if len(candidate) <= max_body_chars:
            current = candidate
        else:
            if current:
                grouped.append(current)
            current = seg

    if current:
        grouped.append(current)

    return grouped


def build_summary_chunks(
    pages: list[dict],
    max_chars: int = 5000,
) -> list[SummarySectionChunk]:
    """Group extracted pages into ordered, context-sized chunks preserving page markers."""
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than 0.")
    if not pages:
        return []

    ordered_pages = sorted(pages, key=lambda p: int(p["page_number"]))
    chunks: list[SummarySectionChunk] = []

    current_blocks: list[str] = []
    current_pages: list[int] = []
    current_len = 0

    def _flush() -> None:
        nonlocal current_blocks, current_pages, current_len
        if not current_blocks:
            return
        combined = "\n\n".join(current_blocks)
        unique_pages = sorted(set(current_pages))
        chunks.append(
            SummarySectionChunk(
                section_index=len(chunks) + 1,
                text=combined,
                page_numbers=unique_pages,
                char_count=len(combined),
            )
        )
        current_blocks = []
        current_pages = []
        current_len = 0

    for page in ordered_pages:
        page_num = int(page["page_number"])
        page_text = (page.get("text") or "").strip()
        if not page_text:
            continue

        header = f"[Page {page_num}]"
        formatted = f"{header}\n{page_text}"

        if len(formatted) > max_chars:
            _flush()
            body_budget = max(200, max_chars - len(header) - 2)
            parts = _split_oversized_page_text(page_text, body_budget)
            for part in parts:
                part_text = f"{header}\n{part}"
                chunks.append(
                    SummarySectionChunk(
                        section_index=len(chunks) + 1,
                        text=part_text,
                        page_numbers=[page_num],
                        char_count=len(part_text),
                    )
                )
            continue

        separator_len = 2 if current_blocks else 0
        if current_len + separator_len + len(formatted) <= max_chars:
            current_blocks.append(formatted)
            current_pages.append(page_num)
            current_len += separator_len + len(formatted)
        else:
            _flush()
            current_blocks.append(formatted)
            current_pages.append(page_num)
            current_len = len(formatted)

    _flush()
    return chunks

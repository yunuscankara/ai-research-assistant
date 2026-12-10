import re


_TURKISH_ABBREVIATIONS = (
    "vb",
    "vd",
    "vs",
    "bkz",
    "örn",
    "dr",
    "prof",
    "doç",
    "yrd",
    "av",
    "mad",
    "md",
    "no",
    "say",
    "sf",
    "yy",
    "ltd",
    "şti",
    "inc",
    "etc",
    "e.g",
    "i.e",
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_ORDINAL_OR_NUMBER_END_RE = re.compile(r"(?:^|\s|\()\d+\.$")
_SINGLE_INITIAL_END_RE = re.compile(r"(?:^|\s|\()[A-ZÇĞİÖŞÜa-zçğıöşü]\.$")


def _is_non_sentence_period(segment: str) -> bool:
    """Return True when a trailing period belongs to an ordinal, initial, or abbreviation."""
    stripped = segment.rstrip()
    if not stripped.endswith("."):
        return False

    if _ORDINAL_OR_NUMBER_END_RE.search(stripped):
        return True

    if _SINGLE_INITIAL_END_RE.search(stripped):
        return True

    lowered = stripped.lower()
    for abbr in _TURKISH_ABBREVIATIONS:
        if lowered.endswith(f"{abbr}."):
            prefix_idx = len(lowered) - len(abbr) - 1
            if prefix_idx == 0 or not lowered[prefix_idx - 1].isalnum():
                return True

    return False


def _split_sentences_turkish(paragraph: str) -> list[str]:
    """Split a paragraph into sentences without breaking Turkish ordinals or abbreviations."""
    raw_parts = _SENTENCE_SPLIT_RE.split(paragraph.strip())
    if len(raw_parts) <= 1:
        return [part.strip() for part in raw_parts if part.strip()]

    sentences: list[str] = []
    buffer = ""

    for part in raw_parts:
        part = part.strip()
        if not part:
            continue

        buffer = f"{buffer} {part}" if buffer else part

        if _is_non_sentence_period(buffer):
            continue

        sentences.append(buffer)
        buffer = ""

    if buffer:
        if sentences and len(buffer) < 40:
            sentences[-1] = f"{sentences[-1]} {buffer}"
        else:
            sentences.append(buffer)

    return sentences


def _split_long_unit_by_words(text: str, chunk_size: int) -> list[str]:
    """Split a long string into pieces <= chunk_size along word boundaries."""
    words = text.split()
    if not words:
        return []

    pieces: list[str] = []
    current = ""

    for word in words:
        if len(word) > chunk_size:
            if current:
                pieces.append(current)
                current = ""
            for start in range(0, len(word), chunk_size):
                pieces.append(word[start : start + chunk_size])
            continue

        candidate = f"{current} {word}" if current else word
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            pieces.append(current)
            current = word

    if current:
        pieces.append(current)

    return pieces


def _paragraph_to_segments(paragraph: str, chunk_size: int) -> list[str]:
    """Break a paragraph into atomic segments each <= chunk_size without cutting words."""
    if len(paragraph) <= chunk_size:
        return [paragraph]

    segments: list[str] = []
    for sentence in _split_sentences_turkish(paragraph):
        if len(sentence) <= chunk_size:
            segments.append(sentence)
            continue

        lines = [line.strip() for line in sentence.splitlines() if line.strip()]
        if len(lines) > 1:
            for line in lines:
                if len(line) <= chunk_size:
                    segments.append(line)
                else:
                    segments.extend(_split_long_unit_by_words(line, chunk_size))
        else:
            segments.extend(_split_long_unit_by_words(sentence, chunk_size))

    return segments


def _extract_word_overlap(text: str, max_overlap: int) -> str:
    """Extract up to max_overlap trailing characters aligned to a word boundary."""
    if max_overlap <= 0 or not text:
        return ""

    if len(text) <= max_overlap:
        return text.strip()

    tail = text[-max_overlap:]
    char_before = text[-max_overlap - 1]

    if char_before.isspace() or tail[0].isspace():
        return tail.lstrip()

    match = re.search(r"\s", tail)
    if match:
        return tail[match.end() :].lstrip()

    return ""


def _rebalance_small_trailing_chunk(
    previous_chunk: str,
    trailing_chunk: str,
    chunk_size: int,
    overlap: int,
    min_chunk_size: int,
) -> list[str]:
    """Merge or rebalance a tiny trailing chunk with its predecessor without exceeding chunk_size."""
    if len(trailing_chunk) >= min_chunk_size:
        return [previous_chunk, trailing_chunk]

    if overlap == 0 and len(previous_chunk) + 1 + len(trailing_chunk) <= chunk_size:
        return [f"{previous_chunk}\n{trailing_chunk}"]

    # If trailing chunk has overlap prepended from previous_chunk, check if novel suffix fits directly.
    if overlap > 0:
        for split_idx in range(len(trailing_chunk)):
            candidate_suffix = trailing_chunk[split_idx:].lstrip()
            if candidate_suffix and previous_chunk.endswith(
                trailing_chunk[:split_idx].rstrip()
            ):
                if len(previous_chunk) + 1 + len(candidate_suffix) <= chunk_size:
                    return [f"{previous_chunk}\n{candidate_suffix}"]

    # Otherwise, move whole trailing words from previous_chunk to trailing_chunk if safe.
    if overlap == 0:
        prev_words = previous_chunk.split()
        moved_words: list[str] = []
        while (
            len(prev_words) > 1
            and len(" ".join(moved_words + [trailing_chunk])) < min_chunk_size
        ):
            candidate_word = prev_words[-1]
            candidate_trailing = f"{candidate_word} {' '.join(moved_words)} {trailing_chunk}".replace(
                "  ", " "
            ).strip()
            candidate_prev = " ".join(prev_words[:-1])
            if (
                len(candidate_trailing) <= chunk_size
                and len(candidate_prev) >= min_chunk_size
            ):
                moved_words.insert(0, prev_words.pop())
            else:
                break

        if moved_words:
            new_prev = " ".join(prev_words)
            new_trailing = f"{' '.join(moved_words)} {trailing_chunk}".strip()
            return [new_prev, new_trailing]

    return [previous_chunk, trailing_chunk]


def _split_oversized_table_block(
    table_block: str,
    chunk_size: int,
    overlap: int,
    effective_min_size: int,
) -> list[str]:
    """Split a Markdown [TABLO] block exceeding chunk_size while preserving headers and rows."""
    lines = [ln.strip() for ln in table_block.splitlines() if ln.strip()]
    if len(lines) < 4 or not lines[2].startswith("| ---"):
        return _split_prose_into_chunks(
            table_block,
            chunk_size=chunk_size,
            overlap=overlap,
            effective_min_size=effective_min_size,
        )

    header = "\n".join(lines[:3])
    data_rows = lines[3:]
    avg_row_len = sum(len(row) for row in data_rows) / len(data_rows)
    # Keep wide multi-item rows (e.g., degree lists, topic lists) isolated with header.
    max_rows_per_chunk = 1 if avg_row_len > 120 else len(data_rows)

    table_chunks: list[str] = []
    current_rows: list[str] = []

    for row in data_rows:
        candidate = header + "\n" + "\n".join(current_rows + [row])
        if current_rows and (
            len(candidate) > chunk_size or len(current_rows) >= max_rows_per_chunk
        ):
            table_chunks.append(header + "\n" + "\n".join(current_rows))
            current_rows = [row]
        else:
            current_rows.append(row)

    if current_rows:
        final_block = header + "\n" + "\n".join(current_rows)
        if len(final_block) <= chunk_size:
            table_chunks.append(final_block)
        else:
            table_chunks.extend(
                _split_prose_into_chunks(
                    final_block,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    effective_min_size=effective_min_size,
                )
            )

    return table_chunks


def _split_prose_into_chunks(
    text: str,
    chunk_size: int,
    overlap: int,
    effective_min_size: int,
) -> list[str]:
    """Split standard prose text into bounded overlapping chunks."""
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]
    if not paragraphs:
        paragraphs = [text]

    segments: list[str] = []
    for paragraph in paragraphs:
        segments.extend(_paragraph_to_segments(paragraph, chunk_size))

    chunks: list[str] = []
    current_chunk = ""

    for segment in segments:
        candidate = f"{current_chunk}\n{segment}" if current_chunk else segment

        if len(candidate) <= chunk_size:
            current_chunk = candidate
            continue

        finished_chunk = current_chunk.strip()
        if finished_chunk:
            chunks.append(finished_chunk)

        max_allowed_overlap = min(overlap, max(0, chunk_size - len(segment) - 1))
        overlap_prefix = _extract_word_overlap(finished_chunk, max_allowed_overlap)

        if overlap_prefix:
            current_chunk = f"{overlap_prefix}\n{segment}".strip()
        else:
            current_chunk = segment

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    if len(chunks) >= 2 and effective_min_size > 0:
        chunks = chunks[:-2] + _rebalance_small_trailing_chunk(
            chunks[-2],
            chunks[-1],
            chunk_size=chunk_size,
            overlap=overlap,
            min_chunk_size=effective_min_size,
        )

    return chunks


def split_text_into_chunks(
    text: str,
    chunk_size: int = 800,
    overlap: int = 100,
    min_chunk_size: int | None = None,
) -> list[str]:
    """Split text into bounded overlapping chunks while preserving Turkish sentences, words, and large tables."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if overlap < 0:
        raise ValueError("overlap cannot be negative")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    effective_min_size = (
        min(100, max(1, chunk_size // 4))
        if min_chunk_size is None
        else min_chunk_size
    )

    if effective_min_size < 0:
        raise ValueError("min_chunk_size cannot be negative")

    if effective_min_size > chunk_size:
        raise ValueError("min_chunk_size cannot exceed chunk_size")

    text = text.strip()
    if not text:
        return []

    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]
    if not paragraphs:
        paragraphs = [text]

    has_oversized_table = any(
        p.startswith("[TABLO]") and len(p) > chunk_size for p in paragraphs
    )
    if not has_oversized_table:
        return _split_prose_into_chunks(
            text,
            chunk_size=chunk_size,
            overlap=overlap,
            effective_min_size=effective_min_size,
        )

    chunks: list[str] = []
    prose_buffer: list[str] = []
    pending_heading = ""

    def _flush_prose(before_table: bool = False) -> None:
        nonlocal pending_heading
        if not prose_buffer:
            return
        prose_text = "\n\n".join(prose_buffer).strip()
        prose_buffer.clear()

        if before_table and len(prose_text) < effective_min_size:
            pending_heading = (
                f"{pending_heading}\n\n{prose_text}".strip()
                if pending_heading
                else prose_text
            )
            return

        if (
            chunks
            and len(prose_text) < effective_min_size
            and len(chunks[-1]) + 2 + len(prose_text) <= chunk_size
        ):
            chunks[-1] = f"{chunks[-1]}\n\n{prose_text}"
        else:
            chunks.extend(
                _split_prose_into_chunks(
                    prose_text,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    effective_min_size=effective_min_size,
                )
            )

    for paragraph in paragraphs:
        if paragraph.startswith("[TABLO]") and len(paragraph) > chunk_size:
            _flush_prose(before_table=True)
            table_chunks = _split_oversized_table_block(
                paragraph,
                chunk_size=chunk_size,
                overlap=overlap,
                effective_min_size=effective_min_size,
            )
            if pending_heading and table_chunks:
                combined_first = f"{pending_heading}\n\n{table_chunks[0]}"
                if len(combined_first) <= chunk_size:
                    table_chunks[0] = combined_first
                else:
                    chunks.append(pending_heading)
                pending_heading = ""
            chunks.extend(table_chunks)
        else:
            if pending_heading:
                prose_buffer.append(pending_heading)
                pending_heading = ""
            prose_buffer.append(paragraph)

    _flush_prose(before_table=False)
    if pending_heading:
        chunks.append(pending_heading)
    return chunks


def split_pages_into_chunks(
    pages: list[dict],
    chunk_size: int = 800,
    overlap: int = 100,
    min_chunk_size: int | None = None,
    source: str | None = None,
) -> list[dict]:
    """Split PDF pages into chunks while preserving page and source metadata."""
    all_chunks = []

    for page in pages:
        page_chunks = split_text_into_chunks(
            page["text"],
            chunk_size=chunk_size,
            overlap=overlap,
            min_chunk_size=min_chunk_size,
        )
        page_source = source or page.get("source")

        for chunk in page_chunks:
            chunk_entry = {
                "text": chunk,
                "page_number": page["page_number"],
            }
            if page_source is not None:
                chunk_entry["source"] = page_source
            all_chunks.append(chunk_entry)

    return all_chunks
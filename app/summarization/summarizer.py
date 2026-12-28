import json
import logging
import re
import time
from typing import Callable

import requests

from app.config import DEFAULT_CONFIG
from app.summarization.chunker import SummarySectionChunk, build_summary_chunks
from app.summarization.extractor import (
    EmptyDocumentError,
    extract_pdf_for_summarization,
    resolve_document_pdf_path,
)
from app.summarization.prompts import (
    build_final_reduce_messages,
    build_intermediate_reduce_messages,
    build_map_messages,
    detect_document_language,
)

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class SummarizationLLMUnavailableError(RuntimeError):
    """Raised when Ollama is unreachable or the configured model is unavailable."""


class SummarizationTimeoutError(TimeoutError):
    """Raised when an Ollama summarization request times out."""


class SummarizationOutputError(RuntimeError):
    """Raised when Ollama returns empty or unparseable structured output."""


def call_ollama_chat(
    messages: list[dict],
    *,
    ollama_url: str = DEFAULT_CONFIG.ollama_url,
    model_name: str = DEFAULT_CONFIG.ollama_model,
    timeout: int = DEFAULT_CONFIG.ollama_timeout,
    temperature: float = DEFAULT_CONFIG.ollama_temperature,
) -> str:
    """Invoke Ollama /api/chat sequentially for a single summarization prompt."""
    try:
        response = requests.post(
            ollama_url,
            json={
                "model": model_name,
                "messages": messages,
                "stream": False,
                "format": "json",
                "options": {
                    "temperature": temperature,
                },
            },
            timeout=timeout,
        )
        response.raise_for_status()
    except requests.Timeout as exc:
        raise SummarizationTimeoutError(
            "Local LLM (Ollama) timed out while generating the summary."
        ) from exc
    except requests.RequestException as exc:
        raise SummarizationLLMUnavailableError(
            f"Local LLM (Ollama) is unavailable: {exc}"
        ) from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise SummarizationOutputError(
            "Ollama returned an invalid JSON HTTP payload."
        ) from exc

    if isinstance(payload, dict) and payload.get("error"):
        err_msg = str(payload["error"])
        if "not found" in err_msg.lower():
            raise SummarizationLLMUnavailableError(
                f"Configured Ollama model '{model_name}' is not available."
            )
        raise SummarizationOutputError(f"Ollama returned an error: {err_msg}")

    message = payload.get("message", {}) if isinstance(payload, dict) else {}
    content = message.get("content", "") if isinstance(message, dict) else ""
    if not isinstance(content, str) or not content.strip():
        raise SummarizationOutputError("Ollama returned an empty response.")

    return content.strip()


def _parse_json_object(raw_text: str) -> dict:
    """Parse a JSON object from model output, tolerating markdown code fences."""
    cleaned = _FENCE_RE.sub("", (raw_text or "").strip()).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass

    raise SummarizationOutputError(
        "Model output could not be parsed as a valid JSON summary."
    )


def _normalize_int_list(raw_values) -> list[int]:
    """Extract clean integer values while rejecting booleans and non-numeric items."""
    if not isinstance(raw_values, list):
        return []
    result: list[int] = []
    for val in raw_values:
        if isinstance(val, int) and not isinstance(val, bool):
            result.append(val)
        elif isinstance(val, str) and val.strip().isdigit():
            result.append(int(val.strip()))
    return result


def _normalize_str_list(raw_values) -> list[str]:
    if not isinstance(raw_values, list):
        return []
    return [str(v).strip() for v in raw_values if str(v).strip()]


def _validate_map_result(raw_map: dict, chunk: SummarySectionChunk) -> dict:
    """Validate and constrain a map summary strictly to its source chunk's pages."""
    allowed_pages = set(chunk.page_numbers)
    cited_pages = [p for p in _normalize_int_list(raw_map.get("source_pages")) if p in allowed_pages]
    if not cited_pages:
        cited_pages = list(chunk.page_numbers)

    concepts: list[dict] = []
    for item in raw_map.get("important_concepts") or []:
        if not isinstance(item, dict):
            continue
        term = str(item.get("term") or "").strip()
        definition = str(item.get("definition") or "").strip()
        if not term or not definition:
            continue
        concept_pages = [
            p for p in _normalize_int_list(item.get("source_pages")) if p in allowed_pages
        ]
        if not concept_pages:
            concept_pages = list(chunk.page_numbers)
        concepts.append(
            {
                "term": term,
                "definition": definition,
                "source_chunk_indices": [chunk.section_index],
                "source_pages": sorted(set(concept_pages)),
            }
        )

    return {
        "chunk_index": chunk.section_index,
        "chunk_indices": [chunk.section_index],
        "section_title": str(raw_map.get("section_title") or f"Section {chunk.section_index}").strip(),
        "summary": str(raw_map.get("summary") or "").strip(),
        "key_points": _normalize_str_list(raw_map.get("key_points")),
        "important_concepts": concepts,
        "numerical_facts": _normalize_str_list(raw_map.get("numerical_facts")),
        "source_pages": sorted(set(cited_pages)),
    }


def _resolve_verified_pages(
    raw_pages,
    raw_chunk_indices,
    chunk_pages_map: dict[int, set[int]],
) -> list[int]:
    """Verify source pages strictly against the actual chunk(s) that produced an item."""
    valid_chunk_indices = [
        idx for idx in _normalize_int_list(raw_chunk_indices) if idx in chunk_pages_map
    ]
    if not valid_chunk_indices:
        return []

    allowed_for_item: set[int] = set()
    for idx in valid_chunk_indices:
        allowed_for_item.update(chunk_pages_map[idx])

    cited = [
        p for p in _normalize_int_list(raw_pages) if p in allowed_for_item
    ]
    if cited:
        return sorted(set(cited))

    return sorted(allowed_for_item)


def _validate_final_summary(
    raw_final: dict,
    chunk_pages_map: dict[int, set[int]],
    map_results: list[dict],
) -> dict:
    """Validate final reduced summary and enforce chunk-scoped citation mapping."""
    overview = str(raw_final.get("overview") or "").strip()
    main_topics = _normalize_str_list(raw_final.get("main_topics"))
    key_findings = _normalize_str_list(raw_final.get("key_findings"))
    conclusion = str(raw_final.get("conclusion") or "").strip()

    sections: list[dict] = []
    for sec in raw_final.get("sections") or []:
        if not isinstance(sec, dict):
            continue
        title = str(sec.get("title") or "").strip()
        content = str(sec.get("content") or "").strip()
        if not title or not content:
            continue
        verified_pages = _resolve_verified_pages(
            sec.get("source_pages"),
            sec.get("source_chunk_indices"),
            chunk_pages_map,
        )
        sections.append(
            {
                "title": title,
                "content": content,
                "source_pages": verified_pages,
            }
        )

    if not sections and map_results:
        for m in map_results:
            if m.get("summary"):
                sections.append(
                    {
                        "title": m["section_title"],
                        "content": m["summary"],
                        "source_pages": list(m["source_pages"]),
                    }
                )

    important_concepts: list[dict] = []
    seen_terms: set[str] = set()
    for concept in raw_final.get("important_concepts") or []:
        if not isinstance(concept, dict):
            continue
        term = str(concept.get("term") or "").strip()
        definition = str(concept.get("definition") or "").strip()
        if not term or not definition:
            continue
        verified_pages = _resolve_verified_pages(
            concept.get("source_pages"),
            concept.get("source_chunk_indices"),
            chunk_pages_map,
        )
        seen_terms.add(term.lower())
        important_concepts.append(
            {
                "term": term,
                "definition": definition,
                "source_pages": verified_pages,
            }
        )

    # Preserve any concepts extracted during map if reduce dropped all of them.
    if not important_concepts and map_results:
        for m in map_results:
            for c in m.get("important_concepts") or []:
                key = c["term"].lower()
                if key not in seen_terms:
                    seen_terms.add(key)
                    important_concepts.append(
                        {
                            "term": c["term"],
                            "definition": c["definition"],
                            "source_pages": list(c["source_pages"]),
                        }
                    )

    if not overview and not sections:
        raise SummarizationOutputError(
            "Final summary output did not contain an overview or any sections."
        )

    return {
        "overview": overview,
        "main_topics": main_topics,
        "sections": sections,
        "important_concepts": important_concepts,
        "key_findings": key_findings,
        "conclusion": conclusion,
    }


def _hierarchical_reduce(
    map_results: list[dict],
    *,
    language: str,
    document_name: str,
    llm_fn: Callable[[list[dict]], str],
    batch_size: int = 5,
    max_reduce_chars: int = 6500,
) -> dict:
    """Hierarchically reduce intermediate summaries sequentially for memory efficiency."""
    current_items = list(map_results)

    while len(current_items) > 1 and (
        len(current_items) > batch_size
        or sum(len(json.dumps(item, ensure_ascii=False)) for item in current_items)
        > max_reduce_chars
    ):
        next_level: list[dict] = []
        for idx in range(0, len(current_items), batch_size):
            batch = current_items[idx : idx + batch_size]
            if len(batch) == 1:
                next_level.append(batch[0])
                continue

            messages = build_intermediate_reduce_messages(
                batch, language=language, document_name=document_name
            )
            raw_resp = llm_fn(messages)
            parsed = _parse_json_object(raw_resp)

            batch_chunk_indices = sorted(
                {
                    ci
                    for item in batch
                    for ci in (item.get("chunk_indices") or [item.get("chunk_index")])
                    if isinstance(ci, int)
                }
            )
            batch_pages = sorted(
                {
                    p
                    for item in batch
                    for p in (item.get("source_pages") or [])
                    if isinstance(p, int)
                }
            )
            next_level.append(
                {
                    "chunk_indices": batch_chunk_indices,
                    "section_title": str(parsed.get("section_title") or "Consolidated Section").strip(),
                    "summary": str(parsed.get("summary") or "").strip(),
                    "key_points": _normalize_str_list(parsed.get("key_points")),
                    "important_concepts": parsed.get("important_concepts") or [],
                    "numerical_facts": _normalize_str_list(parsed.get("numerical_facts")),
                    "source_pages": batch_pages,
                }
            )
        current_items = next_level

    final_messages = build_final_reduce_messages(
        current_items, language=language, document_name=document_name
    )
    raw_final = llm_fn(final_messages)
    return _parse_json_object(raw_final)


def summarize_pages(
    pages: list[dict],
    *,
    document_name: str,
    doc_id: str = "",
    max_chunk_chars: int = 5000,
    reduce_batch_size: int = 5,
    max_reduce_chars: int = 6500,
    llm_fn: Callable[[list[dict]], str] | None = None,
) -> dict:
    """Run sequential map-reduce summarization over extracted PDF pages."""
    if not pages:
        raise EmptyDocumentError("No extractable text found in the PDF.")

    total_start = time.perf_counter()
    active_llm_fn = llm_fn or (lambda msgs: call_ollama_chat(msgs))

    language = detect_document_language(pages)
    chunks = build_summary_chunks(pages, max_chars=max_chunk_chars)
    if not chunks:
        raise EmptyDocumentError("No extractable text found in the PDF.")

    chunk_pages_map = {chunk.section_index: set(chunk.page_numbers) for chunk in chunks}

    map_results: list[dict] = []
    for chunk in chunks:
        step_start = time.perf_counter()
        messages = build_map_messages(
            chunk, language=language, document_name=document_name
        )
        raw_map = active_llm_fn(messages)
        parsed_map = _parse_json_object(raw_map)
        validated_map = _validate_map_result(parsed_map, chunk)
        map_results.append(validated_map)
        logger.info(
            "Summarization map chunk %d/%d (%d chars, pages=%s) completed in %.2fs",
            chunk.section_index,
            len(chunks),
            chunk.char_count,
            chunk.page_numbers,
            time.perf_counter() - step_start,
        )

    reduce_start = time.perf_counter()
    raw_final = _hierarchical_reduce(
        map_results,
        language=language,
        document_name=document_name,
        llm_fn=active_llm_fn,
        batch_size=reduce_batch_size,
        max_reduce_chars=max_reduce_chars,
    )
    validated_summary = _validate_final_summary(
        raw_final, chunk_pages_map, map_results
    )
    logger.info(
        "Summarization reduce completed in %.2fs (total %.2fs)",
        time.perf_counter() - reduce_start,
        time.perf_counter() - total_start,
    )

    return {
        "document_id": doc_id,
        "document_name": document_name,
        "language": language,
        "summary": validated_summary,
    }


def summarize_document(
    collection,
    doc_id: str,
    *,
    max_file_size_mb: float | None = DEFAULT_CONFIG.max_pdf_size_mb,
    max_pages: int | None = DEFAULT_CONFIG.max_pdf_pages,
    max_chunk_chars: int = 5000,
    llm_fn: Callable[[list[dict]], str] | None = None,
) -> dict:
    """Resolve, extract, and summarize a stored PDF document by doc_id."""
    details, pdf_path = resolve_document_pdf_path(collection, doc_id)
    extraction = extract_pdf_for_summarization(
        pdf_path,
        max_file_size_mb=max_file_size_mb,
        max_pages=max_pages,
    )
    return summarize_pages(
        extraction["pages"],
        document_name=details["document_name"],
        doc_id=details["doc_id"],
        max_chunk_chars=max_chunk_chars,
        llm_fn=llm_fn,
    )

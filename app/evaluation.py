import argparse
import json
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from app.config import DEFAULT_CONFIG
from app.embedding import generate_embeddings, load_embedding_model
from app.hybrid_search import (
    BM25Index,
    filter_hybrid_evidence,
    hybrid_search_chunks,
)
from app.llm import check_ollama_health, generate_answer
from app.reranker import (
    hybrid_rerank_search_chunks,
    load_reranker_model,
    rerank_candidates,
)
from app.vector_store import (
    create_vector_store,
    filter_results_by_distance,
    search_similar_chunks,
)
from main import (
    build_context_blocks,
    extract_traceable_citations,
    index_document,
    run_rag_query,
)

_TURKISH_STOPWORDS = {
    "acaba",
    "ama",
    "ancak",
    "arasında",
    "artık",
    "ayrıca",
    "bazı",
    "belge",
    "belgede",
    "belgelerde",
    "bilgi",
    "bilgisi",
    "bir",
    "biri",
    "birkaç",
    "bu",
    "buna",
    "bunun",
    "çok",
    "daha",
    "dahi",
    "değil",
    "diğer",
    "diye",
    "doğru",
    "dolayı",
    "edilir",
    "edilen",
    "eğer",
    "en",
    "gibi",
    "göre",
    "hangi",
    "hariç",
    "hem",
    "her",
    "hiç",
    "için",
    "içinde",
    "ile",
    "ilgili",
    "ise",
    "işte",
    "kadar",
    "karşı",
    "kendi",
    "ki",
    "kim",
    "mı",
    "mi",
    "mu",
    "mü",
    "nasıl",
    "ne",
    "neden",
    "neler",
    "nerede",
    "olan",
    "olarak",
    "olduğunu",
    "olduğu",
    "olmak",
    "olup",
    "olur",
    "önce",
    "örneğin",
    "özellikle",
    "sadece",
    "sayfa",
    "sonra",
    "soru",
    "soruya",
    "şekilde",
    "tarafından",
    "tüm",
    "üzere",
    "var",
    "ve",
    "veya",
    "ya",
    "yani",
    "yapılır",
    "yer",
    "yeterli",
    "yok",
    "kaynak",
}

_ABSTENTION_CLAUSE_PATTERNS = (
    "yeterli ve ilgili bilgi bulunamadı",
    "yeterli bilgi bulunmamaktadır",
    "yeterli bilgi yok",
    "yeterli bilgi içermemektedir",
    "yeterli bilgi sağlamamaktadır",
    "bilgi bulunmamaktadır",
    "bilgi bulunmamaktaydı",
    "bilgi bulunmuyor",
    "bilgi bulunamadı",
    "bilgi yer almamaktadır",
    "bilgi mevcut değildir",
    "bilgi mevcut değil",
    "bilgi verilmemiştir",
    "bilgi verilmemiş",
    "bilgi verilmemektedir",
    "bilgi vermemektedir",
    "bilgi içermemektedir",
    "bilgi sağlamamaktadır",
    "bilgi yok",
    "bilgisi yok",
    "veri bulunmamaktadır",
    "veri bulunmuyor",
    "veri bulunamadı",
    "veri yoktur",
    "veri yok",
    "başvurulamamıştır",
    "başvurulamamaktadır",
    "başvurulamıyor",
    "belirtildiği yok",
    "kaynakta belirtilmedi",
    "kaynaklarda belirtilmedi",
    "belgede belirtilmedi",
    "metinde belirtilmedi",
    "rehberde belirtilmedi",
    "kaynakta yer almıyor",
    "kaynaklarda yer almıyor",
    "yer almamaktadır",
    "yer almamaktaydı",
    "yer almıyor",
    "yer almayan",
    "belirtilmemiştir",
    "belirtilmemiş",
    "belirtilmemekte",
    "sınırlı olarak bulunmamaktadır",
    "do not contain enough information",
    "does not contain enough information",
    "insufficient information",
    "not mentioned in the",
)

_ABSTENTION_CLAUSE_REGEXES = (
    re.compile(
        r"\b(?:kaynak|kaynaklar|kaynakta|kaynaklarda|metin|metinde|belge|belgede|rehber|rehberde|doküman|dokümanda|parça|parçalarda|kanıt|kanıtlar)(?:[a-zçğıöşü']*)\b.*\b(?:belirtmedi|belirtilmedi|vermedi|vermemektedir|vermemiştir|içermemektedir|sağlamamaktadır|açıklamamaktadır|bulunmamaktadır|bulunmamaktaydı|bulunmuyor|bulunamadı|yoktur|başvurulamamıştır|başvurulamamaktadır)\b"
    ),
    re.compile(
        r"\b(?:bilgi|bilgisi|bilgiler|veri|veriler|açıklama|detay|ayrıntı|kayıt|bulgu)\b.*\b(?:bulunmamaktadır|bulunmamaktaydı|bulunmamakta|bulunmuyor|bulunamadı|verilmemiştir|verilmemiş|verilmemekte|sağlanmamıştır|sağlanmamış|mevcut değildir|mevcut değil|yoktur)\b"
    ),
)

_PARTIAL_CAVEAT_PREFIXES = (
    "bu kriterlerin dışında",
    "bunun dışında",
    "tablo ve diğer sorular için",
    "daha fazla bilgi",
    "diğer sorular için",
    "ek olarak",
)

_NUMBER_TOKEN_RE = re.compile(r"%?\d+(?:[.,:]\d+)*%?")
_WORD_TOKEN_RE = re.compile(r"[a-zçğıöşü0-9]+")
_RAW_PAGE_REF_RE = re.compile(r"Sayfa\s*:?\s*(\d+)", re.IGNORECASE)
_RAW_CITATION_RE = re.compile(
    r"Kaynak\s*:\s*([^,\n\)]+?)\s*,\s*Sayfa\s*:\s*(\d+)",
    re.IGNORECASE,
)
_EVIDENCE_HEADER_RE = re.compile(
    r"\(?\s*Kanıt\s*\d+\s*\|\s*Kaynak\s*:[^|\n\)]+\|\s*Sayfa\s*:\s*\d+\s*\)?",
    re.IGNORECASE,
)
_GENERIC_PAREN_CITATION_RE = re.compile(
    r"\(\s*(?:Kaynak|Kayıt)\s*[^)]*\)",
    re.IGNORECASE,
)


def normalize_turkish_text(text: str) -> str:
    """Normalize Turkish casing, apostrophes, and whitespace for robust comparison."""
    lowered = text.replace("İ", "i").replace("I", "ı").lower()
    lowered = lowered.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", lowered).strip()


def load_golden_dataset(dataset_path: str | Path) -> dict:
    """Load and validate a Golden Dataset JSON file."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {path.resolve()}")

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError("Golden dataset must be a JSON object with an 'items' list.")

    if not data["items"]:
        raise ValueError("Golden dataset 'items' list cannot be empty.")

    required_fields = {"id", "question", "answerable"}
    for idx, item in enumerate(data["items"]):
        missing = required_fields - set(item.keys())
        if missing:
            raise ValueError(
                f"Golden dataset item at index {idx} is missing fields: {sorted(missing)}"
            )
        if not isinstance(item["answerable"], bool):
            raise ValueError(
                f"Item '{item['id']}' field 'answerable' must be boolean."
            )
        item.setdefault("expected_pages", [])
        item.setdefault("relevant_evidence", [])
        item.setdefault("expected_answer_facts", [])
        item.setdefault("expected_source", None)
        item.setdefault("expected_answer", "")
        item.setdefault("category", "general")

    return data


def _chunk_matches_expected_location(chunk: dict, item: dict) -> bool:
    """Check whether a retrieved chunk matches expected source and page constraints."""
    metadata = chunk.get("metadata") or {}
    expected_source = item.get("expected_source")
    expected_pages = item.get("expected_pages") or []

    if expected_source and metadata.get("source") != expected_source:
        return False

    if expected_pages and metadata.get("page_number") not in expected_pages:
        return False

    return True


def _is_chunk_relevant(chunk: dict, item: dict) -> bool:
    """Determine if a retrieved chunk is relevant for an answerable Golden Dataset item."""
    if not item.get("answerable"):
        return False

    if not _chunk_matches_expected_location(chunk, item):
        return False

    evidence_list = item.get("relevant_evidence") or []
    if not evidence_list:
        return True

    norm_chunk = normalize_turkish_text(chunk.get("text", ""))
    return any(
        normalize_turkish_text(ev) in norm_chunk for ev in evidence_list
    )


def evaluate_retrieval_for_item(
    item: dict,
    candidates: list[dict],
    top_k: int,
) -> dict:
    """Compute Recall@K, Reciprocal Rank, Hit@K, and chunk precision for one item."""
    top_candidates = candidates[:top_k]

    if not item.get("answerable"):
        return {
            "id": item["id"],
            "answerable": False,
            "retrieved_count": len(top_candidates),
            "top_distance": top_candidates[0]["distance"] if top_candidates else None,
        }

    relevant_flags = [_is_chunk_relevant(chunk, item) for chunk in top_candidates]
    relevant_count = sum(1 for flag in relevant_flags if flag)
    hit = 1.0 if relevant_count > 0 else 0.0

    reciprocal_rank = 0.0
    for rank, flag in enumerate(relevant_flags, start=1):
        if flag:
            reciprocal_rank = 1.0 / rank
            break

    evidence_list = item.get("relevant_evidence") or []
    if evidence_list:
        relevant_texts = [
            normalize_turkish_text(chunk.get("text", ""))
            for chunk, flag in zip(top_candidates, relevant_flags)
            if flag
        ]
        matched_evidence = sum(
            1
            for ev in evidence_list
            if any(normalize_turkish_text(ev) in txt for txt in relevant_texts)
        )
        recall_at_k = matched_evidence / len(evidence_list)
    else:
        expected_pages = set(item.get("expected_pages") or [])
        if expected_pages:
            found_pages = {
                (chunk.get("metadata") or {}).get("page_number")
                for chunk, flag in zip(top_candidates, relevant_flags)
                if flag
            }
            recall_at_k = len(found_pages & expected_pages) / len(expected_pages)
        else:
            recall_at_k = hit

    precision_at_k = (
        relevant_count / len(top_candidates) if top_candidates else 0.0
    )

    return {
        "id": item["id"],
        "answerable": True,
        "hit_at_k": hit,
        "recall_at_k": recall_at_k,
        "reciprocal_rank": reciprocal_rank,
        "relevant_chunk_precision": precision_at_k,
        "relevant_chunks_found": relevant_count,
        "retrieved_count": len(top_candidates),
        "top_distance": top_candidates[0]["distance"] if top_candidates else None,
    }


def _strip_citation_markup(text: str) -> str:
    """Remove evidence/citation wrappers so abstention and support checks focus on claims."""
    cleaned = _EVIDENCE_HEADER_RE.sub(" ", text)
    cleaned = _GENERIC_PAREN_CITATION_RE.sub(" ", cleaned)
    cleaned = _RAW_CITATION_RE.sub(" ", cleaned)
    cleaned = _RAW_PAGE_REF_RE.sub(" ", cleaned)
    # Remove Turkish case suffixes detached when stripping citations like "Sayfa: 43'de".
    cleaned = re.sub(r"(?:^|\s)'[a-zçğıöşü]+\b", " ", cleaned)
    # Remove leading standalone citation labels such as "Kaynak: sample.pdf, Sayfa: 5'ten alıntılmıştır."
    cleaned = re.sub(
        r"(?im)^\s*(?:Kaynak|Kayıt)\s*:.*?(?:alıntılmıştır\.?)?\s*$",
        " ",
        cleaned,
    )
    return cleaned


def _split_answer_clauses(body: str) -> list[str]:
    """Split an answer body into normalized non-empty sentences or bullet clauses."""
    clauses: list[str] = []
    for raw_line in body.splitlines():
        line = raw_line.strip().lstrip("•-*").strip()
        if not line:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            cleaned = sentence.strip(" \t\r\n()[]")
            if cleaned:
                clauses.append(cleaned)
    return clauses


_QUESTION_RESTATEMENT_OR_NEED_REGEXES = (
    re.compile(
        r"\b(?:bulmak|belirlemek|hesaplamak|öğrenmek|yanıtlamak|cevaplamak)\s+için\b.*\b(?:gereken|gerekli|yeterli|ek)\s+(?:bilgi|veri|kaynak|detay)\b"
    ),
    re.compile(
        r"\b(?:bilgi|bilgiler|veri|veriler|detay|ayrıntı)\s+(?:verilmesi|sağlanması|sunulması|paylaşılması)\s+(?:gerekmektedir|gerekiyor|gerekir|lazımdır)\b"
    ),
    re.compile(
        r"\b(?:bilgiye|veriye|kaynağa|detaya)\s+(?:ihtiyaç|gerek)\s+(?:vardır|duyulmaktadır|bulunmaktadır)\b"
    ),
)


def _is_abstention_clause(clause: str) -> bool:
    """Return True if a single clause expresses inability to answer from the document."""
    norm = normalize_turkish_text(clause)
    if any(norm.startswith(prefix) for prefix in _PARTIAL_CAVEAT_PREFIXES):
        return True
    if any(pattern in norm for pattern in _ABSTENTION_CLAUSE_PATTERNS):
        return True
    return any(regex.search(norm) for regex in _ABSTENTION_CLAUSE_REGEXES)


def _is_question_restatement_or_need_clause(clause: str) -> bool:
    """Return True if a clause only restates the query's information need without answering it."""
    norm = normalize_turkish_text(clause)
    return any(regex.search(norm) for regex in _QUESTION_RESTATEMENT_OR_NEED_REGEXES)


def is_abstention_answer(answer: str) -> bool:
    """Return True only when the whole answer is a refusal/abstention rather than a factual reply with a caveat."""
    if not answer or not answer.strip():
        return False

    body = _strip_citation_markup(answer)
    clauses = _split_answer_clauses(body)
    if not clauses:
        return False

    abstention_count = 0
    substantive_clauses: list[str] = []

    for clause in clauses:
        if _is_abstention_clause(clause):
            abstention_count += 1
        elif _is_question_restatement_or_need_clause(clause):
            # Question restatements / info-need wrappers are non-substantive, not factual answers.
            continue
        else:
            norm_clause = normalize_turkish_text(clause)
            content_tokens = [
                tok
                for tok in _WORD_TOKEN_RE.findall(norm_clause)
                if len(tok) >= 3 and tok not in _TURKISH_STOPWORDS
            ]
            # Ignore trivial intro wrappers like "belirtildiği üzere:" when checking substance.
            if len(content_tokens) >= 2:
                substantive_clauses.append(clause)

    if abstention_count == 0:
        return False

    if not substantive_clauses:
        return True

    # If the answer contains meaningful factual claims (e.g. a complete answer plus a trailing disclaimer),
    # treat it as an attempted answer rather than a full abstention.
    return False


def _token_supported_by_context(token: str, context_norm: str, context_tokens: set[str]) -> bool:
    """Check whether a salient token or its Turkish stem prefix appears in retrieved context."""
    if token in context_tokens or token in context_norm:
        return True
    if len(token) >= 6:
        stem = token[:5]
        return any(ctx_tok.startswith(stem) for ctx_tok in context_tokens)
    return False


def score_answer_support(answer: str, context_text: str) -> dict:
    """Heuristic groundedness check comparing answer tokens and numbers to retrieved context."""
    if not answer.strip():
        return {
            "support_score": 0.0,
            "token_support": 0.0,
            "numeric_support": 0.0,
            "unsupported_numbers": [],
            "supported": False,
        }

    # Remove explicit citation tags so formatting words do not skew token support.
    body = _RAW_CITATION_RE.sub("", answer)
    body = _RAW_PAGE_REF_RE.sub("", body)

    norm_body = normalize_turkish_text(body)
    norm_context = normalize_turkish_text(context_text)

    context_tokens = set(_WORD_TOKEN_RE.findall(norm_context))
    body_tokens = [
        tok
        for tok in _WORD_TOKEN_RE.findall(norm_body)
        if len(tok) >= 4 and tok not in _TURKISH_STOPWORDS
    ]

    if body_tokens:
        supported_tokens = sum(
            1
            for tok in body_tokens
            if _token_supported_by_context(tok, norm_context, context_tokens)
        )
        token_support = supported_tokens / len(body_tokens)
    else:
        token_support = 1.0

    answer_numbers = _NUMBER_TOKEN_RE.findall(norm_body)
    unsupported_numbers: list[str] = []
    if answer_numbers:
        for num in answer_numbers:
            bare = num.strip("%")
            if num not in norm_context and bare not in norm_context:
                unsupported_numbers.append(num)
        numeric_support = (len(answer_numbers) - len(unsupported_numbers)) / len(
            answer_numbers
        )
        support_score = 0.6 * token_support + 0.4 * numeric_support
    else:
        numeric_support = 1.0
        support_score = token_support

    supported = support_score >= 0.65 and len(unsupported_numbers) == 0

    return {
        "support_score": round(support_score, 4),
        "token_support": round(token_support, 4),
        "numeric_support": round(numeric_support, 4),
        "unsupported_numbers": unsupported_numbers,
        "supported": supported,
    }


def score_citation_correctness(
    answer: str,
    evidence: list[dict],
    item: dict,
) -> dict:
    """Verify that citations in the answer trace back to retrieved evidence and expected pages."""
    traceable = extract_traceable_citations(answer, evidence)

    # Detect any citation attempts in the raw answer (including fabricated ones).
    raw_explicit = [
        (src.strip(), int(pg)) for src, pg in _RAW_CITATION_RE.findall(answer)
    ]
    raw_pages = [int(pg) for pg in _RAW_PAGE_REF_RE.findall(answer)]

    valid_evidence_pairs = {
        (
            (ev.get("metadata") or {}).get("source"),
            (ev.get("metadata") or {}).get("page_number"),
        )
        for ev in evidence
    }
    valid_evidence_pages = {pair[1] for pair in valid_evidence_pairs if pair[1] is not None}

    has_fabricated = any(
        pair not in valid_evidence_pairs for pair in raw_explicit
    ) or any(pg not in valid_evidence_pages for pg in raw_pages)

    if not item.get("answerable"):
        correct = (not has_fabricated) and (
            is_abstention_answer(answer) or len(raw_explicit) == 0
        )
        return {
            "traceable_citations": traceable,
            "has_fabricated_citation": has_fabricated,
            "citation_correct": correct,
        }

    expected_source = item.get("expected_source")
    expected_pages = set(item.get("expected_pages") or [])

    expected_hits = [
        (src, pg)
        for src, pg in traceable
        if (not expected_source or src == expected_source)
        and (not expected_pages or pg in expected_pages)
    ]

    citation_correct = (len(expected_hits) > 0) and (not has_fabricated)

    return {
        "traceable_citations": traceable,
        "has_fabricated_citation": has_fabricated,
        "expected_citation_hits": expected_hits,
        "citation_correct": citation_correct,
    }


def _compute_fact_coverage(answer: str, expected_facts: list[str]) -> float:
    """Measure how many expected factual anchors appear in the generated answer."""
    if not expected_facts:
        return 1.0

    norm_answer = normalize_turkish_text(answer)
    answer_tokens = set(_WORD_TOKEN_RE.findall(norm_answer))

    hits = 0
    for fact in expected_facts:
        norm_fact = normalize_turkish_text(fact)
        if norm_fact in norm_answer:
            hits += 1
        elif len(norm_fact) >= 6 and _token_supported_by_context(
            norm_fact, norm_answer, answer_tokens
        ):
            hits += 1
    return hits / len(expected_facts)


def evaluate_pipeline(
    dataset: dict,
    pdf_paths: list[str],
    top_k: int = DEFAULT_CONFIG.top_k,
    max_distance: float = DEFAULT_CONFIG.max_distance,
    include_generation: bool = True,
    answer_fn=None,
    evaluation_mode: str | None = None,
    embedding_model=None,
    retrieval_mode: str = "dense",
    hybrid_candidate_k: int = DEFAULT_CONFIG.hybrid_candidate_k,
    rrf_k: int = DEFAULT_CONFIG.rrf_k,
    reranker_model=None,
    rerank_candidate_k: int = DEFAULT_CONFIG.rerank_candidate_k,
    rerank_batch_size: int = DEFAULT_CONFIG.rerank_batch_size,
) -> dict:
    """Run isolated RAG retrieval and optional answer-quality evaluation on a Golden Dataset."""
    mode = retrieval_mode.strip().lower()
    if mode not in {"dense", "hybrid", "hybrid-rerank"}:
        raise ValueError(
            f"Unsupported retrieval_mode '{retrieval_mode}'. "
            "Expected 'dense', 'hybrid', or 'hybrid-rerank'."
        )

    items = dataset["items"]
    model = embedding_model or load_embedding_model()

    reranker_load_ms = 0.0
    active_reranker = reranker_model
    if mode == "hybrid-rerank" and active_reranker is None:
        t_rerank_load0 = time.perf_counter()
        active_reranker = load_reranker_model()
        reranker_load_ms = (time.perf_counter() - t_rerank_load0) * 1000.0

    ollama_status = None
    active_answer_fn = answer_fn
    resolved_mode = evaluation_mode

    if include_generation and active_answer_fn is None:
        ollama_status = check_ollama_health()
        if ollama_status["reachable"] and ollama_status["model_available"]:
            active_answer_fn = generate_answer
            resolved_mode = resolved_mode or "full_ollama"
        else:
            include_generation = False
            resolved_mode = "retrieval_only"
    elif include_generation:
        resolved_mode = resolved_mode or "full_custom_fn"
    else:
        resolved_mode = resolved_mode or "retrieval_only"

    with tempfile.TemporaryDirectory() as tmp_dir:
        collection = create_vector_store(
            persist_directory=tmp_dir,
            collection_name="eval_collection",
        )
        indexed_docs = [
            index_document(
                pdf_path=pdf_path,
                collection=collection,
                model=model,
                chunk_size=DEFAULT_CONFIG.chunk_size,
                overlap=DEFAULT_CONFIG.chunk_overlap,
            )
            for pdf_path in pdf_paths
        ]

        bm25_build_ms = 0.0
        bm25_index = None
        if mode in {"hybrid", "hybrid-rerank"}:
            t_build0 = time.perf_counter()
            bm25_index = BM25Index.from_collection(collection)
            bm25_build_ms = (time.perf_counter() - t_build0) * 1000.0

        per_item_results: list[dict] = []
        dense_times_ms: list[float] = []
        bm25_times_ms: list[float] = []
        hybrid_times_ms: list[float] = []
        rerank_times_ms: list[float] = []

        for item in items:
            question = item["question"]
            query_embedding = generate_embeddings([question], model)[0]

            if mode == "dense":
                t0 = time.perf_counter()
                raw_results = search_similar_chunks(
                    query_embedding,
                    collection,
                    n_results=top_k,
                    max_distance=None,
                )
                dense_times_ms.append((time.perf_counter() - t0) * 1000.0)
                raw_candidates = filter_results_by_distance(
                    raw_results, max_distance=None
                )
                usable_candidates = filter_results_by_distance(
                    raw_results, max_distance=max_distance
                )
            elif mode == "hybrid":
                fetch_k = max(hybrid_candidate_k, top_k)
                t_dense0 = time.perf_counter()
                raw_dense = search_similar_chunks(
                    query_embedding,
                    collection,
                    n_results=fetch_k,
                    max_distance=None,
                )
                filter_results_by_distance(raw_dense, max_distance=None)
                dense_times_ms.append((time.perf_counter() - t_dense0) * 1000.0)

                t_bm250 = time.perf_counter()
                bm25_index.search(question, top_k=fetch_k)
                bm25_times_ms.append((time.perf_counter() - t_bm250) * 1000.0)

                t_rrf0 = time.perf_counter()
                hybrid_out = hybrid_search_chunks(
                    query=question,
                    query_embedding=query_embedding,
                    collection=collection,
                    n_results=top_k,
                    candidate_k=hybrid_candidate_k,
                    rrf_k=rrf_k,
                    bm25_index=bm25_index,
                )
                hybrid_times_ms.append((time.perf_counter() - t_rrf0) * 1000.0)

                raw_candidates = hybrid_out["evidence"]
                usable_candidates = filter_hybrid_evidence(
                    raw_candidates,
                    raw_top_distance=hybrid_out["raw_top_distance"],
                    max_distance=max_distance,
                )
            else:
                pool_k = max(rerank_candidate_k, top_k)
                fetch_k = max(hybrid_candidate_k, pool_k)

                t_hyb0 = time.perf_counter()
                hybrid_pool_out = hybrid_search_chunks(
                    query=question,
                    query_embedding=query_embedding,
                    collection=collection,
                    n_results=pool_k,
                    candidate_k=fetch_k,
                    rrf_k=rrf_k,
                    bm25_index=bm25_index,
                )
                hybrid_ms = (time.perf_counter() - t_hyb0) * 1000.0
                hybrid_times_ms.append(hybrid_ms)

                t_rerank0 = time.perf_counter()
                reranked_out = rerank_candidates(
                    query=question,
                    candidates=hybrid_pool_out["evidence"],
                    reranker_model=active_reranker,
                    top_k=top_k,
                    batch_size=rerank_batch_size,
                )
                rerank_times_ms.append((time.perf_counter() - t_rerank0) * 1000.0)

                raw_candidates = reranked_out
                usable_candidates = filter_hybrid_evidence(
                    raw_candidates,
                    raw_top_distance=hybrid_pool_out["raw_top_distance"],
                    max_distance=max_distance,
                )

            retrieval_eval = evaluate_retrieval_for_item(
                item, raw_candidates, top_k=top_k
            )
            retrieval_eval["usable_evidence_count"] = len(usable_candidates)

            entry = {
                "id": item["id"],
                "category": item["category"],
                "question": question,
                "answerable": item["answerable"],
                "retrieval": retrieval_eval,
            }

            if include_generation and active_answer_fn is not None:
                rag_result = run_rag_query(
                    query=question,
                    collection=collection,
                    model=model,
                    n_results=top_k,
                    max_distance=max_distance,
                    apply_threshold=True,
                    answer_fn=active_answer_fn,
                    retrieval_mode=mode,
                    hybrid_candidate_k=hybrid_candidate_k,
                    rrf_k=rrf_k,
                    bm25_index=bm25_index,
                    reranker_model=active_reranker,
                    rerank_candidate_k=rerank_candidate_k,
                    rerank_batch_size=rerank_batch_size,
                )

                if item["answerable"]:
                    if rag_result["answered"] and not is_abstention_answer(
                        rag_result["answer"]
                    ):
                        fact_cov = _compute_fact_coverage(
                            rag_result["answer"],
                            item.get("expected_answer_facts") or [],
                        )
                        support_eval = score_answer_support(
                            rag_result["answer"], rag_result["context"]
                        )
                        citation_eval = score_citation_correctness(
                            rag_result["answer"], rag_result["evidence"], item
                        )
                        success = fact_cov >= 0.60 and support_eval["supported"]
                    else:
                        fact_cov = 0.0
                        support_eval = {
                            "support_score": 0.0,
                            "supported": False,
                            "unsupported_numbers": [],
                        }
                        citation_eval = {
                            "traceable_citations": [],
                            "has_fabricated_citation": False,
                            "citation_correct": False,
                        }
                        success = False

                    entry["generation"] = {
                        "answered": rag_result["answered"],
                        "answer": rag_result["answer"],
                        "fact_coverage": round(fact_cov, 4),
                        "answer_success": success,
                        "support": support_eval,
                        "citation": citation_eval,
                        "evidence_count": len(rag_result["evidence"]),
                    }
                else:
                    rejected_pre_llm = not rag_result["answered"]
                    abstained_by_llm = (
                        rag_result["answered"]
                        and is_abstention_answer(rag_result["answer"])
                    )
                    rejected = rejected_pre_llm or abstained_by_llm
                    citation_eval = score_citation_correctness(
                        rag_result["answer"], rag_result["evidence"], item
                    )
                    entry["generation"] = {
                        "answered": rag_result["answered"],
                        "answer": rag_result["answer"],
                        "rejected_properly": rejected,
                        "rejected_pre_llm": rejected_pre_llm,
                        "abstained_by_llm": abstained_by_llm,
                        "citation": citation_eval,
                        "evidence_count": len(rag_result["evidence"]),
                    }

            per_item_results.append(entry)

    answerable_items = [r for r in per_item_results if r["answerable"]]
    unanswerable_items = [r for r in per_item_results if not r["answerable"]]

    n_ans = max(len(answerable_items), 1)
    n_unans = max(len(unanswerable_items), 1)
    retrieval_metrics = {
        "top_k": top_k,
        "max_distance": max_distance,
        "answerable_count": len(answerable_items),
        "unanswerable_count": len(unanswerable_items),
        "recall_at_k": round(
            sum(r["retrieval"]["recall_at_k"] for r in answerable_items) / n_ans, 4
        ),
        "mrr": round(
            sum(r["retrieval"]["reciprocal_rank"] for r in answerable_items) / n_ans, 4
        ),
        "hit_rate_at_k": round(
            sum(r["retrieval"]["hit_at_k"] for r in answerable_items) / n_ans, 4
        ),
        "relevant_chunk_precision_at_k": round(
            sum(r["retrieval"]["relevant_chunk_precision"] for r in answerable_items)
            / n_ans,
            4,
        ),
        "avg_usable_evidence_answerable": round(
            sum(r["retrieval"]["usable_evidence_count"] for r in answerable_items)
            / n_ans,
            4,
        ),
        "avg_usable_evidence_unanswerable": round(
            sum(r["retrieval"]["usable_evidence_count"] for r in unanswerable_items)
            / n_unans,
            4,
        )
        if unanswerable_items
        else 0.0,
        "total_usable_evidence_count": sum(
            r["retrieval"]["usable_evidence_count"] for r in per_item_results
        ),
    }

    answer_quality_metrics = None
    if include_generation:
        n_unans = max(len(unanswerable_items), 1)
        answered_answerables = [
            r for r in answerable_items if r["generation"]["answered"]
        ]
        n_answered = max(len(answered_answerables), 1)

        answer_quality_metrics = {
            "answerable_success_rate": round(
                sum(
                    1
                    for r in answerable_items
                    if r["generation"]["answer_success"]
                )
                / n_ans,
                4,
            ),
            "avg_fact_coverage": round(
                sum(r["generation"]["fact_coverage"] for r in answerable_items)
                / n_ans,
                4,
            ),
            "avg_answer_support": round(
                sum(
                    r["generation"]["support"]["support_score"]
                    for r in answered_answerables
                )
                / n_answered,
                4,
            )
            if answered_answerables
            else 0.0,
            "supported_answer_rate": round(
                sum(
                    1
                    for r in answered_answerables
                    if r["generation"]["support"]["supported"]
                )
                / n_answered,
                4,
            )
            if answered_answerables
            else 0.0,
            "citation_correctness_rate": round(
                sum(
                    1
                    for r in answerable_items
                    if r["generation"]["citation"]["citation_correct"]
                )
                / n_ans,
                4,
            ),
            "unanswerable_rejection_rate": round(
                sum(
                    1
                    for r in unanswerable_items
                    if r["generation"]["rejected_properly"]
                )
                / n_unans,
                4,
            )
            if unanswerable_items
            else None,
            "pre_llm_threshold_rejection_rate": round(
                sum(
                    1
                    for r in unanswerable_items
                    if r["generation"]["rejected_pre_llm"]
                )
                / n_unans,
                4,
            )
            if unanswerable_items
            else None,
        }

    return {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_name": dataset.get("dataset_name", "unnamed"),
            "total_questions": len(items),
            "top_k": top_k,
            "max_distance": max_distance,
            "retrieval_mode": mode,
            "hybrid_candidate_k": (
                hybrid_candidate_k if mode in {"hybrid", "hybrid-rerank"} else None
            ),
            "rrf_k": rrf_k if mode in {"hybrid", "hybrid-rerank"} else None,
            "reranker_model": (
                DEFAULT_CONFIG.reranker_model_name if mode == "hybrid-rerank" else None
            ),
            "rerank_candidate_k": (
                rerank_candidate_k if mode == "hybrid-rerank" else None
            ),
            "rerank_batch_size": (
                rerank_batch_size if mode == "hybrid-rerank" else None
            ),
            "chunk_size": DEFAULT_CONFIG.chunk_size,
            "chunk_overlap": DEFAULT_CONFIG.chunk_overlap,
            "embedding_model": DEFAULT_CONFIG.embedding_model_name,
            "llm_model": DEFAULT_CONFIG.ollama_model,
            "evaluation_mode": resolved_mode,
            "ollama_status": ollama_status,
            "indexed_documents": indexed_docs,
            "timing_ms": {
                "bm25_index_build_ms": round(bm25_build_ms, 3),
                "reranker_load_ms": round(reranker_load_ms, 3),
                "avg_dense_query_ms": round(
                    sum(dense_times_ms) / max(len(dense_times_ms), 1), 3
                )
                if dense_times_ms
                else 0.0,
                "avg_bm25_query_ms": round(
                    sum(bm25_times_ms) / max(len(bm25_times_ms), 1), 3
                )
                if bm25_times_ms
                else 0.0,
                "avg_hybrid_query_ms": round(
                    sum(hybrid_times_ms) / max(len(hybrid_times_ms), 1), 3
                )
                if hybrid_times_ms
                else 0.0,
                "avg_rerank_query_ms": round(
                    sum(rerank_times_ms) / max(len(rerank_times_ms), 1), 3
                )
                if rerank_times_ms
                else 0.0,
            },
        },
        "retrieval_metrics": retrieval_metrics,
        "answer_quality_metrics": answer_quality_metrics,
        "limitations": [
            "Recall@K and MRR rely on substring evidence matching against Golden Dataset phrases; semantically equivalent paraphrases absent from 'relevant_evidence' are not counted.",
            "Answer Support / Groundedness uses lexical token prefix and numeric matching against retrieved context; it cannot catch subtle logical inversions or row-column swaps inside complex tables.",
            "Unanswerable rejection checks pre-LLM distance thresholding and Turkish/English abstention phrases; nuanced partial refusals may require manual review.",
        ],
        "per_item_results": per_item_results,
    }


def format_evaluation_report(report: dict) -> str:
    """Format evaluation metrics and per-item diagnostics as a readable text report."""
    meta = report["metadata"]
    ret = report["retrieval_metrics"]
    ans = report.get("answer_quality_metrics")

    lines = [
        "=" * 60,
        "RAG EVALUATION REPORT",
        "=" * 60,
        f"Dataset          : {meta['dataset_name']} ({meta['total_questions']} questions)",
        f"Evaluation Mode  : {meta['evaluation_mode']}",
        f"Embedding Model  : {meta['embedding_model']}",
        f"Top-K / Threshold: K={meta['top_k']} | max_distance={meta['max_distance']}",
        "",
        "--- RETRIEVAL METRICS (Independent of LLM) ---",
        f"Recall@{ret['top_k']}                  : {ret['recall_at_k']:.4f}",
        f"MRR                       : {ret['mrr']:.4f}",
        f"Hit Rate@{ret['top_k']}                : {ret['hit_rate_at_k']:.4f}",
        f"Relevant Chunk Precision@{ret['top_k']}: {ret['relevant_chunk_precision_at_k']:.4f}",
        f"Avg Usable Evidence (Ans) : {ret['avg_usable_evidence_answerable']:.4f}",
        f"Avg Usable Evidence (Unan): {ret['avg_usable_evidence_unanswerable']:.4f}",
        f"Total Usable Evidence     : {ret['total_usable_evidence_count']}",
    ]

    if ans is not None:
        lines.extend(
            [
                "",
                "--- ANSWER QUALITY METRICS ---",
                f"Answerable Success Rate      : {ans['answerable_success_rate']:.4f}",
                f"Avg Fact Coverage            : {ans['avg_fact_coverage']:.4f}",
                f"Avg Answer Support           : {ans['avg_answer_support']:.4f}",
                f"Supported Answer Rate        : {ans['supported_answer_rate']:.4f}",
                f"Citation Correctness Rate    : {ans['citation_correctness_rate']:.4f}",
                f"Unanswerable Rejection Rate  : {ans['unanswerable_rejection_rate']}",
                f"Pre-LLM Threshold Rejection  : {ans['pre_llm_threshold_rejection_rate']}",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "--- ANSWER QUALITY METRICS ---",
                "Skipped (LLM generation disabled or Ollama unreachable).",
            ]
        )

    lines.extend(["", "--- PER-ITEM SUMMARY ---"])
    for item in report["per_item_results"]:
        r = item["retrieval"]
        if item["answerable"]:
            status = (
                f"Recall={r['recall_at_k']:.2f} RR={r['reciprocal_rank']:.2f} "
                f"usable={r['usable_evidence_count']}/{r['retrieved_count']} "
                f"dist={r['top_distance']:.4f}"
                if r["top_distance"] is not None
                else "no results"
            )
            gen = item.get("generation")
            if gen:
                status += (
                    f" | success={gen['answer_success']} "
                    f"support={gen['support']['support_score']:.2f} "
                    f"cite={gen['citation']['citation_correct']}"
                )
        else:
            status = (
                f"unanswerable usable={r['usable_evidence_count']}/{r['retrieved_count']} "
                f"top_dist={r['top_distance']:.4f}"
                if r["top_distance"] is not None
                else "unanswerable no results"
            )
            gen = item.get("generation")
            if gen:
                status += (
                    f" | rejected={gen['rejected_properly']} "
                    f"(pre_llm={gen['rejected_pre_llm']})"
                )
        lines.append(f"[{item['id']} | {item['category']}] {status}")

    lines.extend(["", "--- LIMITATIONS ---"])
    for lim in report.get("limitations", []):
        lines.append(f"- {lim}")
    lines.append("=" * 60)
    return "\n".join(lines)


def save_evaluation_report(report: dict, output_path: str | Path) -> Path:
    """Persist the structured evaluation report as JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    return out


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run RAG Retrieval and Answer Quality Evaluation"
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_CONFIG.golden_dataset_path,
        help=f"Path to Golden Dataset JSON (default: {DEFAULT_CONFIG.golden_dataset_path}).",
    )
    parser.add_argument(
        "--pdf",
        action="append",
        dest="pdf_paths",
        help="PDF path(s) to evaluate against (default: dataset source_document or data/sample.pdf).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_CONFIG.top_k,
        help=f"Top-K chunks for retrieval metrics (default: {DEFAULT_CONFIG.top_k}).",
    )
    parser.add_argument(
        "--max-distance",
        type=float,
        default=DEFAULT_CONFIG.max_distance,
        help=f"Cosine distance threshold for rejection (default: {DEFAULT_CONFIG.max_distance}).",
    )
    parser.add_argument(
        "--run-llm",
        action="store_true",
        help="Also run answer generation against Ollama if available.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_CONFIG.eval_results_path,
        help=f"Output JSON report path (default: {DEFAULT_CONFIG.eval_results_path}).",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=["dense", "hybrid", "hybrid-rerank"],
        default="dense",
        help="Retrieval mode for evaluation: 'dense', 'hybrid', or 'hybrid-rerank' (default: dense).",
    )
    parser.add_argument(
        "--hybrid-k",
        type=int,
        default=DEFAULT_CONFIG.hybrid_candidate_k,
        help=f"Candidate count fetched from each retriever in hybrid mode (default: {DEFAULT_CONFIG.hybrid_candidate_k}).",
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=DEFAULT_CONFIG.rrf_k,
        help=f"Reciprocal Rank Fusion constant k (default: {DEFAULT_CONFIG.rrf_k}).",
    )
    parser.add_argument(
        "--rerank-candidates",
        type=int,
        default=DEFAULT_CONFIG.rerank_candidate_k,
        help=f"RRF candidate pool size for Cross-Encoder reranking (default: {DEFAULT_CONFIG.rerank_candidate_k}).",
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    dataset = load_golden_dataset(args.dataset)
    pdf_paths = args.pdf_paths or [
        dataset.get("source_document") or "data/sample.pdf"
    ]

    report = evaluate_pipeline(
        dataset=dataset,
        pdf_paths=pdf_paths,
        top_k=args.top_k,
        max_distance=args.max_distance,
        include_generation=args.run_llm,
        retrieval_mode=args.retrieval_mode,
        hybrid_candidate_k=args.hybrid_k,
        rrf_k=args.rrf_k,
        rerank_candidate_k=args.rerank_candidates,
    )
    print(format_evaluation_report(report))
    saved_path = save_evaluation_report(report, args.output)
    print(f"\nSaved JSON evaluation report to: {saved_path}")


if __name__ == "__main__":
    main()

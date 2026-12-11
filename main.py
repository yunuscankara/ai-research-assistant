import argparse
import re
from pathlib import Path

from app.chunker import split_pages_into_chunks
from app.config import DEFAULT_CONFIG
from app.embedding import generate_embeddings, load_embedding_model
from app.hybrid_search import (
    build_where_filter,
    filter_hybrid_evidence,
    hybrid_search_chunks,
)
from app.llm import MODEL_NAME as LLM_MODEL_NAME
from app.llm import generate_answer
from app.pdf_reader import compute_file_hash, extract_pages_from_pdf
from app.reranker import hybrid_rerank_search_chunks
from app.vector_store import (
    DEFAULT_DB_PATH,
    add_chunks_to_store,
    create_vector_store,
    filter_results_by_distance,
    get_configured_max_distance,
    is_document_indexed,
    search_similar_chunks,
)

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Belgelerde bu soruyu yanıtlayabilecek yeterli ve ilgili bilgi bulunamadı."
)

_EXPLICIT_CITATION_RE = re.compile(
    r"Kaynak\s*:\s*([^,\n\)]+?)\s*,\s*Sayfa\s*:\s*(\d+)",
    re.IGNORECASE,
)
_PAGE_MENTION_RE = re.compile(r"Sayfa\s*:?\s*(\d+)", re.IGNORECASE)


def build_context_blocks(evidence_items: list[dict]) -> str:
    """Format retrieved evidence blocks with explicit source filename and page headers."""
    context_parts: list[str] = []

    for index, item in enumerate(evidence_items, start=1):
        metadata = item.get("metadata") or {}
        source = metadata.get("source", "Unknown")
        page_number = metadata.get("page_number", "Unknown")
        context_parts.append(
            f"[Kanıt {index} | Kaynak: {source} | Sayfa: {page_number}]\n{item['text']}"
        )

    return "\n\n".join(context_parts)


def extract_traceable_citations(
    answer: str,
    evidence_items: list[dict],
) -> list[tuple[str, int]]:
    """Extract only source/page citations present in both the answer and retrieved evidence."""
    valid_pairs: set[tuple[str, int]] = set()
    pages_to_sources: dict[int, set[str]] = {}

    for item in evidence_items:
        metadata = item.get("metadata") or {}
        source = metadata.get("source")
        page_number = metadata.get("page_number")
        if source is not None and isinstance(page_number, int):
            valid_pairs.add((source, page_number))
            pages_to_sources.setdefault(page_number, set()).add(source)

    matched: set[tuple[str, int]] = set()

    for raw_source, raw_page in _EXPLICIT_CITATION_RE.findall(answer):
        page_num = int(raw_page)
        cleaned_source = raw_source.strip()
        if (cleaned_source, page_num) in valid_pairs:
            matched.add((cleaned_source, page_num))

    if not matched:
        for raw_page in _PAGE_MENTION_RE.findall(answer):
            page_num = int(raw_page)
            for source in pages_to_sources.get(page_num, set()):
                matched.add((source, page_num))

    return sorted(matched, key=lambda pair: (pair[0], pair[1]))


def index_document(
    pdf_path: str,
    collection,
    model,
    chunk_size: int = DEFAULT_CONFIG.chunk_size,
    overlap: int = DEFAULT_CONFIG.chunk_overlap,
) -> dict:
    """Index a PDF into ChromaDB only if its content hash is not already present."""
    path_obj = Path(pdf_path)
    source_name = path_obj.name
    source_path = str(path_obj)
    doc_hash = compute_file_hash(pdf_path)

    if is_document_indexed(
        collection,
        doc_hash=doc_hash,
        source=source_name,
        source_path=source_path,
    ):
        return {
            "status": "skipped",
            "source": source_name,
            "doc_hash": doc_hash,
            "chunks_indexed": 0,
            "pages_count": 0,
        }

    pages = extract_pages_from_pdf(pdf_path)
    chunks = split_pages_into_chunks(
        pages,
        chunk_size=chunk_size,
        overlap=overlap,
        source=source_name,
    )

    if not chunks:
        return {
            "status": "empty",
            "source": source_name,
            "doc_hash": doc_hash,
            "chunks_indexed": 0,
            "pages_count": len(pages),
        }

    chunk_texts = [chunk["text"] for chunk in chunks]
    embeddings = generate_embeddings(chunk_texts, model)

    stored = add_chunks_to_store(
        chunks,
        embeddings,
        collection,
        source=source_name,
        doc_hash=doc_hash,
        source_path=source_path,
    )

    return {
        "status": "indexed" if stored else "skipped",
        "source": source_name,
        "doc_hash": doc_hash,
        "chunks_indexed": len(chunks) if stored else 0,
        "pages_count": len(pages),
    }


def run_rag_query(
    query: str,
    collection,
    model,
    n_results: int = DEFAULT_CONFIG.top_k,
    max_distance: float | None = None,
    apply_threshold: bool = True,
    answer_fn=generate_answer,
    retrieval_mode: str = DEFAULT_CONFIG.retrieval_mode,
    document_ids: str | list[str] | tuple[str, ...] | set[str] | None = None,
    where: dict | None = None,
    hybrid_candidate_k: int = DEFAULT_CONFIG.hybrid_candidate_k,
    rrf_k: int = DEFAULT_CONFIG.rrf_k,
    bm25_index=None,
    reranker_model=None,
    rerank_candidate_k: int = DEFAULT_CONFIG.rerank_candidate_k,
    rerank_batch_size: int = DEFAULT_CONFIG.rerank_batch_size,
) -> dict:
    """Retrieve distance-filtered evidence (dense, hybrid, or hybrid-rerank) and answer if supported."""
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Please enter a non-empty question.")

    mode = retrieval_mode.strip().lower()
    if mode not in {"dense", "hybrid", "hybrid-rerank"}:
        raise ValueError(
            f"Unsupported retrieval_mode '{retrieval_mode}'. "
            "Expected 'dense', 'hybrid', or 'hybrid-rerank'."
        )

    threshold = None
    if apply_threshold:
        threshold = (
            get_configured_max_distance()
            if max_distance is None
            else max_distance
        )

    resolved_where, is_empty_selection = build_where_filter(
        document_ids=document_ids, where=where
    )
    if is_empty_selection:
        return {
            "answered": False,
            "answer": INSUFFICIENT_EVIDENCE_MESSAGE,
            "evidence": [],
            "cited_sources": [],
            "context": "",
            "threshold_used": threshold,
            "raw_top_distance": None,
            "retrieval_mode": mode,
        }

    query_embedding = generate_embeddings([cleaned_query], model)[0]

    if mode == "dense":
        raw_results = search_similar_chunks(
            query_embedding,
            collection,
            n_results=n_results,
            max_distance=None,
            where=resolved_where,
        )
        raw_distances = (raw_results.get("distances") or [[]])[0]
        raw_top_distance = min(raw_distances) if raw_distances else None
        evidence = filter_results_by_distance(raw_results, max_distance=threshold)
    elif mode == "hybrid":
        hybrid_result = hybrid_search_chunks(
            query=cleaned_query,
            query_embedding=query_embedding,
            collection=collection,
            n_results=n_results,
            candidate_k=hybrid_candidate_k,
            rrf_k=rrf_k,
            bm25_index=bm25_index,
            where=resolved_where,
        )
        raw_top_distance = hybrid_result["raw_top_distance"]
        evidence = filter_hybrid_evidence(
            hybrid_result["evidence"],
            raw_top_distance=raw_top_distance,
            max_distance=threshold,
        )
    else:
        rerank_result = hybrid_rerank_search_chunks(
            query=cleaned_query,
            query_embedding=query_embedding,
            collection=collection,
            reranker_model=reranker_model,
            n_results=n_results,
            hybrid_candidate_k=hybrid_candidate_k,
            rerank_candidate_k=rerank_candidate_k,
            rrf_k=rrf_k,
            batch_size=rerank_batch_size,
            bm25_index=bm25_index,
            where=resolved_where,
        )
        raw_top_distance = rerank_result["raw_top_distance"]
        evidence = filter_hybrid_evidence(
            rerank_result["evidence"],
            raw_top_distance=raw_top_distance,
            max_distance=threshold,
        )

    if not evidence:
        return {
            "answered": False,
            "answer": INSUFFICIENT_EVIDENCE_MESSAGE,
            "evidence": [],
            "cited_sources": [],
            "context": "",
            "threshold_used": threshold,
            "raw_top_distance": raw_top_distance,
            "retrieval_mode": mode,
        }

    context = build_context_blocks(evidence)
    answer = answer_fn(question=cleaned_query, context=context)
    cited_sources = extract_traceable_citations(answer, evidence)

    return {
        "answered": True,
        "answer": answer,
        "evidence": evidence,
        "cited_sources": cited_sources,
        "context": context,
        "threshold_used": threshold,
        "raw_top_distance": raw_top_distance,
        "retrieval_mode": mode,
    }


def _parse_args():
    parser = argparse.ArgumentParser(
        description="AI Research Assistant - Local RAG CLI"
    )
    parser.add_argument(
        "--pdf",
        action="append",
        dest="pdf_paths",
        help="Path to a PDF file to index (can be passed multiple times). Defaults to data/sample.pdf.",
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Skip indexing and query the existing ChromaDB collection directly.",
    )
    parser.add_argument(
        "-q",
        "--query",
        type=str,
        default=None,
        help="Question to ask without waiting for interactive input.",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default=DEFAULT_DB_PATH,
        help=f"ChromaDB persistence directory (default: {DEFAULT_DB_PATH}).",
    )
    parser.add_argument(
        "--n-results",
        type=int,
        default=DEFAULT_CONFIG.top_k,
        help=f"Maximum candidate chunks to retrieve before distance filtering (default: {DEFAULT_CONFIG.top_k}).",
    )
    parser.add_argument(
        "--max-distance",
        type=float,
        default=None,
        help="Maximum cosine distance threshold (overrides RAG_MAX_DISTANCE).",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=["dense", "hybrid", "hybrid-rerank"],
        default=DEFAULT_CONFIG.retrieval_mode,
        help=(
            "Retrieval mode to use: 'dense', 'hybrid', or 'hybrid-rerank' "
            f"(default: {DEFAULT_CONFIG.retrieval_mode})."
        ),
    )
    parser.add_argument(
        "--rerank-candidates",
        type=int,
        default=DEFAULT_CONFIG.rerank_candidate_k,
        help=(
            "Number of RRF candidates forwarded to Cross-Encoder reranking in "
            f"'hybrid-rerank' mode (default: {DEFAULT_CONFIG.rerank_candidate_k})."
        ),
    )
    parser.add_argument(
        "--doc-id",
        action="append",
        dest="doc_ids",
        default=None,
        help="Optional document ID filter (can be passed multiple times).",
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    pdf_paths = args.pdf_paths or ["data/sample.pdf"]

    try:
        print("Loading embedding model...")
        model = load_embedding_model()

        print(f"Opening ChromaDB at '{args.db_path}'...")
        collection = create_vector_store(persist_directory=args.db_path)

        if not args.skip_index:
            for pdf_path in pdf_paths:
                print(f"Checking PDF: {pdf_path}")
                index_result = index_document(
                    pdf_path=pdf_path,
                    collection=collection,
                    model=model,
                    chunk_size=800,
                    overlap=100,
                )
                if index_result["status"] == "skipped":
                    print(
                        f"- Skipped unchanged document: {index_result['source']}"
                    )
                elif index_result["status"] == "indexed":
                    print(
                        f"- Indexed {index_result['chunks_indexed']} chunks "
                        f"from {index_result['pages_count']} pages ({index_result['source']})."
                    )
                else:
                    print(f"- No chunks generated for: {index_result['source']}")

        print(f"Total chunks in collection: {collection.count()}")

        query = (
            args.query.strip()
            if args.query is not None
            else input("\nSorunuzu yazın: ").strip()
        )

        if not query:
            print("Please enter a question.")
            return

        print("\nQuestion:", query)
        print("Searching for relevant evidence...")

        rag_result = run_rag_query(
            query=query,
            collection=collection,
            model=model,
            n_results=args.n_results,
            max_distance=args.max_distance,
            retrieval_mode=args.retrieval_mode,
            document_ids=args.doc_ids,
            rerank_candidate_k=args.rerank_candidates,
        )

        print("\n" + "=" * 50)
        print("RETRIEVED EVIDENCE (GETİRİLEN KANITLAR)")
        print("=" * 50)

        if not rag_result["evidence"]:
            print(
                f"No chunks passed distance threshold ({rag_result['threshold_used']}). "
                f"Closest distance: {rag_result['raw_top_distance']}"
            )
        else:
            for index, item in enumerate(rag_result["evidence"], start=1):
                metadata = item.get("metadata") or {}
                source = metadata.get("source", "Unknown")
                page_number = metadata.get("page_number", "Unknown")
                distance = item.get("distance")
                dist_str = f"{distance:.4f}" if distance is not None else "N/A"
                extra = ""
                if item.get("rrf_score") is not None:
                    extra += f" | RRF: {item['rrf_score']:.4f}"
                if item.get("rerank_score") is not None:
                    extra += f" | Rerank: {item['rerank_score']:.4f}"
                print(
                    f"\n--- Evidence {index} | Source: {source} | Page: {page_number} | Distance: {dist_str}{extra} ---"
                )
                print(item["text"])

        print("\n" + "=" * 50)
        if rag_result["answered"]:
            print(f"GENERATED ANSWER ({LLM_MODEL_NAME}) - UNVERIFIED MODEL OUTPUT")
        else:
            print("SYSTEM RESPONSE (LLM NOT CALLED)")
        print("=" * 50)
        print(rag_result["answer"])

        if rag_result["answered"]:
            print("\nTraceable Sources Cited in Answer:")
            if rag_result["cited_sources"]:
                for source, page_number in rag_result["cited_sources"]:
                    print(f"- {source}, page {page_number}")
            else:
                print(
                    "- Yanıtta eşleşen açık kaynak atfı bulunamadı "
                    "(doğrulama için yukarıdaki Getirilen Kanıtlar bölümüne bakınız)."
                )

        print("=" * 50)

    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"\nError: {error}")


if __name__ == "__main__":
    main()
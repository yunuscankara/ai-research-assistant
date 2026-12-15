import argparse
import re
import sys

from app.config import DEFAULT_CONFIG
from app.document_manager import (
    DocumentNotFoundError,
    check_documents_integrity,
    delete_document,
    get_document_details,
    list_documents,
    reindex_document,
)
from app.embedding import generate_embeddings, load_embedding_model
from app.hybrid_search import (
    build_where_filter,
    filter_hybrid_evidence,
    hybrid_search_chunks,
)
from app.ingestion import ingest_pdf, ingest_pdfs
from app.llm import MODEL_NAME as LLM_MODEL_NAME
from app.llm import generate_answer
from app.reranker import hybrid_rerank_search_chunks
from app.vector_store import (
    DEFAULT_DB_PATH,
    create_vector_store,
    filter_results_by_distance,
    get_configured_max_distance,
    list_indexed_documents,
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
    max_file_size_mb: float | None = DEFAULT_CONFIG.max_pdf_size_mb,
    max_pages: int | None = DEFAULT_CONFIG.max_pdf_pages,
) -> dict:
    """Index a PDF into ChromaDB only if its content hash is not already present."""
    return ingest_pdf(
        pdf_path=pdf_path,
        collection=collection,
        model=model,
        chunk_size=chunk_size,
        overlap=overlap,
        max_file_size_mb=max_file_size_mb,
        max_pages=max_pages,
    )


def run_rag_query(
    query: str,
    collection,
    model,
    n_results: int = DEFAULT_CONFIG.top_k,
    max_distance: float | None = None,
    apply_threshold: bool = True,
    answer_fn=None,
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

    active_answer_fn = generate_answer if answer_fn is None else answer_fn
    context = build_context_blocks(evidence)
    answer = active_answer_fn(question=cleaned_query, context=context)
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


def _parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="AI Research Assistant - Local RAG CLI"
    )
    parser.add_argument(
        "--ingest",
        nargs="+",
        dest="ingest_paths",
        default=None,
        help="One or more PDF paths to validate and ingest into ChromaDB.",
    )
    parser.add_argument(
        "--list-docs",
        action="store_true",
        help="List all indexed documents and their doc_ids in ChromaDB.",
    )
    parser.add_argument(
        "--pdf",
        action="append",
        dest="pdf_paths",
        help="Legacy flag to ingest/index specific PDF path(s) before querying.",
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Skip ingestion/indexing and query the existing ChromaDB collection directly.",
    )
    parser.add_argument(
        "--max-size-mb",
        type=float,
        default=DEFAULT_CONFIG.max_pdf_size_mb,
        help=f"Maximum allowed PDF size in MB (default: {DEFAULT_CONFIG.max_pdf_size_mb}).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=DEFAULT_CONFIG.max_pdf_pages,
        help=f"Maximum allowed PDF page count (default: {DEFAULT_CONFIG.max_pdf_pages}).",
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
    management_group = parser.add_mutually_exclusive_group()
    management_group.add_argument(
        "--doc-info",
        dest="doc_info_id",
        type=str,
        default=None,
        help="Show detailed metadata and warnings for an indexed document ID.",
    )
    management_group.add_argument(
        "--delete-doc",
        dest="delete_doc_id",
        type=str,
        default=None,
        help="Safely delete an indexed document and its vector chunks (requires --confirm).",
    )
    management_group.add_argument(
        "--reindex-doc",
        dest="reindex_doc_id",
        type=str,
        default=None,
        help="Re-validate and re-index a single existing document by its doc_id.",
    )
    management_group.add_argument(
        "--check-docs",
        action="store_true",
        help="Run a read-only document integrity and consistency check on ChromaDB.",
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Explicitly confirm destructive --delete-doc removal from ChromaDB.",
    )
    args = parser.parse_args(argv)

    has_exclusive_mgmt = bool(
        args.doc_info_id or args.delete_doc_id or args.reindex_doc_id or args.check_docs
    )
    if args.confirm and not args.delete_doc_id:
        parser.error("--confirm can only be used together with --delete-doc.")
    if has_exclusive_mgmt and (args.ingest_paths or args.list_docs or args.query is not None):
        parser.error(
            "--doc-info, --delete-doc, --reindex-doc, and --check-docs cannot be combined with --ingest, --list-docs, or --query."
        )
    if args.pdf_paths and (args.doc_info_id or args.delete_doc_id or args.check_docs):
        parser.error("--pdf cannot be combined with --doc-info, --delete-doc, or --check-docs.")
    if args.pdf_paths and args.reindex_doc_id and len(args.pdf_paths) > 1:
        parser.error("--reindex-doc accepts at most one --pdf path override.")

    return args


def _format_file_size(size_bytes: int | None) -> str:
    """Format byte size into readable units or N/A if unavailable."""
    if size_bytes is None:
        return "N/A"
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _print_ingestion_report(batch_result: dict) -> None:
    """Display per-file ingestion status, metadata, warnings, and errors."""
    print("\n" + "=" * 50)
    print("INGESTION SUMMARY")
    print("=" * 50)
    for res in batch_result["results"]:
        status = res["status"].upper()
        name = res["document_name"]
        if res["status"] == "failed":
            print(f"- [{status}] {name} | Error: {res['error']}")
            continue

        doc_id = res.get("doc_id") or "N/A"
        if res["status"] == "duplicate":
            print(
                f"- [DUPLICATE] {name} | matches '{res.get('duplicate_of')}' "
                f"(doc_id={doc_id}, chunks=0 added)"
            )
        elif res["status"] == "skipped":
            print(
                f"- [SKIPPED] {name} | unchanged (doc_id={doc_id})"
            )
        else:
            print(
                f"- [{status}] {name} | doc_id={doc_id} | "
                f"pages={res['pages_count']}/{res['total_pages']} | "
                f"chunks={res['chunks_indexed']}"
            )
        for warning in res.get("warnings") or []:
            print(f"    Warning: {warning}")

    counts = batch_result["counts"]
    print(
        f"Totals -> indexed={counts['indexed']}, updated={counts['updated']}, "
        f"skipped={counts['skipped']}, duplicate={counts['duplicate']}, "
        f"empty={counts['empty']}, failed={counts['failed']}"
    )
    print("=" * 50)


def _print_indexed_documents(documents: list[dict]) -> None:
    """Display all indexed documents stored in ChromaDB."""
    print("\n" + "=" * 50)
    print("INDEXED DOCUMENTS")
    print("=" * 50)
    if not documents:
        print(
            "No documents are currently indexed. "
            "Use 'python main.py --ingest <path/to/file.pdf>' to add documents."
        )
    else:
        for doc in documents:
            size_str = _format_file_size(doc.get("file_size_bytes"))
            indexed_at = doc.get("indexed_at") or "N/A"
            status = doc.get("status") or "indexed"
            print(
                f"- {doc['document_name']} | doc_id={doc['doc_id']} | "
                f"pages={doc['page_count']} | chunks={doc['chunk_count']} | "
                f"size={size_str} | status={status} | indexed_at={indexed_at}"
            )
    print("=" * 50)


def _print_document_details(details: dict) -> None:
    """Display comprehensive metadata and ingestion warnings for a single document."""
    print("\n" + "=" * 50)
    print("DOCUMENT DETAILS")
    print("=" * 50)
    print(f"Document Name    : {details['document_name']}")
    print(f"Document ID      : {details['doc_id']}")
    print(f"File Hash        : {details['file_hash'] or 'N/A'}")
    print(
        f"Pages            : {details['page_count']} "
        f"(extracted chunks cover {details.get('extracted_page_count', details['page_count'])} pages)"
    )
    print(f"Chunk Count      : {details['chunk_count']}")
    print(f"File Size        : {_format_file_size(details.get('file_size_bytes'))}")
    print(
        f"Source Path      : {details.get('source_path') or 'N/A'} "
        f"(on disk: {'yes' if details.get('source_exists') else 'no/unknown'})"
    )
    print(f"Status           : {details.get('status') or 'N/A'}")
    print(f"Indexed At       : {details.get('indexed_at') or 'N/A'}")
    print(f"Last Updated At  : {details.get('last_updated_at') or 'N/A'}")
    warnings = details.get("extraction_warnings") or []
    if warnings:
        print("Extraction Warnings:")
        for warning in warnings:
            print(f"  - {warning}")
    else:
        print("Extraction Warnings: None")
    print("=" * 50)


def _print_integrity_report(report: dict) -> None:
    """Display read-only document integrity check findings."""
    print("\n" + "=" * 50)
    print("DOCUMENT INTEGRITY CHECK (READ-ONLY)")
    print("=" * 50)
    print(f"Healthy          : {report['healthy']}")
    print(f"Total Documents  : {report['total_documents']}")
    print(f"Total Chunks     : {report['total_chunks']}")
    issues = report.get("issues") or []
    if not issues:
        print("Issues           : None detected.")
    else:
        print(f"Issues Detected  : {len(issues)}")
        for issue in issues:
            print(f"  - [{issue['type']}] {issue['detail']}")
    print("=" * 50)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    ingest_targets: list[str] = []
    if args.ingest_paths:
        ingest_targets.extend(args.ingest_paths)
    if args.pdf_paths and not args.reindex_doc_id:
        ingest_targets.extend(args.pdf_paths)

    try:
        print(f"Opening ChromaDB at '{args.db_path}'...")
        collection = create_vector_store(persist_directory=args.db_path)

        if args.doc_info_id:
            details = get_document_details(collection, args.doc_info_id)
            _print_document_details(details)
            return 0

        if args.delete_doc_id:
            details = get_document_details(collection, args.delete_doc_id)
            if not args.confirm:
                _print_document_details(details)
                print(
                    "Deletion NOT executed (missing --confirm). Original PDF files on disk are never deleted.\n"
                    f"To confirm removing ONLY this document's {details['chunk_count']} chunk(s) from ChromaDB, run:\n"
                    f'  python main.py --db-path {args.db_path} --delete-doc "{details["doc_id"]}" --confirm'
                )
                return 1

            del_report = delete_document(collection, args.delete_doc_id)
            print("\n" + "=" * 50)
            print("DOCUMENT DELETION REPORT")
            print("=" * 50)
            print(f"Status           : {del_report['status'].upper()}")
            print(f"Document Name    : {del_report['document_name']}")
            print(f"Document ID      : {del_report['doc_id']}")
            print(f"Chunks Deleted   : {del_report['chunks_deleted']}")
            print(f"Remaining Chunks : {del_report['remaining_for_doc_id']} (for deleted doc_id)")
            print(
                f"Collection Total : {del_report['collection_total_before']} -> "
                f"{del_report['collection_total_after']}"
            )
            print("=" * 50)
            return 0

        if args.reindex_doc_id:
            print("Loading embedding model...")
            model = load_embedding_model()
            override_pdf = args.pdf_paths[0] if args.pdf_paths else None
            reindex_report = reindex_document(
                collection=collection,
                doc_id=args.reindex_doc_id,
                model=model,
                pdf_path=override_pdf,
                chunk_size=DEFAULT_CONFIG.chunk_size,
                overlap=DEFAULT_CONFIG.chunk_overlap,
                max_file_size_mb=args.max_size_mb,
                max_pages=args.max_pages,
            )
            print("\n" + "=" * 50)
            print("DOCUMENT RE-INDEX REPORT")
            print("=" * 50)
            print(f"Status           : {reindex_report['status'].upper()}")
            print(f"Document Name    : {reindex_report['document_name']}")
            print(
                f"Document ID      : {reindex_report['doc_id']}"
                + (
                    f" -> {reindex_report['new_doc_id']}"
                    if reindex_report["new_doc_id"] != reindex_report["doc_id"]
                    else ""
                )
            )
            print(
                f"Chunk Count      : {reindex_report['old_chunk_count']} -> "
                f"{reindex_report['new_chunk_count']}"
            )
            print(f"Details          : {reindex_report['message']}")
            for warning in reindex_report.get("warnings") or []:
                print(f"  Warning: {warning}")
            print("=" * 50)
            return 0

        if args.check_docs:
            integrity_report = check_documents_integrity(collection)
            _print_integrity_report(integrity_report)
            return 0 if integrity_report["healthy"] else 1

        model = None
        has_ingestion_failures = False

        if ingest_targets and not args.skip_index:
            print("Loading embedding model...")
            model = load_embedding_model()
            batch_result = ingest_pdfs(
                pdf_paths=ingest_targets,
                collection=collection,
                model=model,
                chunk_size=DEFAULT_CONFIG.chunk_size,
                overlap=DEFAULT_CONFIG.chunk_overlap,
                max_file_size_mb=args.max_size_mb,
                max_pages=args.max_pages,
            )
            _print_ingestion_report(batch_result)
            has_ingestion_failures = batch_result["has_failures"]

        if args.list_docs:
            _print_indexed_documents(list_documents(collection))

        print(f"Total chunks in collection: {collection.count()}")

        # Pure ingestion or listing exits cleanly unless the user also asked a question.
        if (args.ingest_paths or args.list_docs) and args.query is None:
            return 1 if has_ingestion_failures else 0

        if collection.count() == 0:
            print(
                f"No documents are indexed in '{args.db_path}'. "
                "Ingest a PDF first with: python main.py --ingest <path/to/file.pdf>"
            )
            return 1

        if args.doc_ids:
            known_ids = {doc["doc_id"] for doc in list_indexed_documents(collection)}
            missing_ids = [doc_id for doc_id in args.doc_ids if doc_id not in known_ids]
            if missing_ids and len(missing_ids) == len(args.doc_ids):
                print(
                    f"No indexed document found matching doc_id(s): {', '.join(missing_ids)}"
                )
                return 1

        query = (
            args.query.strip()
            if args.query is not None
            else input("\nSorunuzu yazın: ").strip()
        )

        if not query:
            print("Please enter a question.")
            return 1

        if model is None:
            print("Loading embedding model...")
            model = load_embedding_model()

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
                source = metadata.get("document_name") or metadata.get("source", "Unknown")
                doc_id = metadata.get("doc_id", "Unknown")
                page_number = metadata.get("page_number", "Unknown")
                distance = item.get("distance")
                dist_str = f"{distance:.4f}" if distance is not None else "N/A"
                extra = ""
                if item.get("rrf_score") is not None:
                    extra += f" | RRF: {item['rrf_score']:.4f}"
                if item.get("rerank_score") is not None:
                    extra += f" | Rerank: {item['rerank_score']:.4f}"
                print(
                    f"\n--- Evidence {index} | Source: {source} (doc_id={doc_id}) | Page: {page_number} | Distance: {dist_str}{extra} ---"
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
        return 1 if has_ingestion_failures else 0

    except (FileNotFoundError, ValueError, RuntimeError, DocumentNotFoundError) as error:
        print(f"\nError: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
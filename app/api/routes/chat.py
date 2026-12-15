import logging

import requests
from fastapi import APIRouter, Depends, HTTPException, status
from starlette.concurrency import run_in_threadpool

from app.api.dependencies import BackendRuntime, get_runtime
from app.api.schemas.chat import ChatRequest, ChatResponse, ChatSource
from app.document_manager import DocumentNotFoundError, get_document_details
from app.evaluation import is_abstention_answer
from app.reranker import RerankerLoadError
from main import INSUFFICIENT_EVIDENCE_MESSAGE, run_rag_query

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])


def _build_verified_sources(rag_result: dict) -> list[ChatSource]:
    """Map traceable (source, page) citations directly to retrieved evidence chunks."""
    if not rag_result.get("answered"):
        return []
    answer_text = rag_result.get("answer") or ""
    if is_abstention_answer(answer_text):
        return []

    evidence = rag_result.get("evidence") or []
    cited_pairs = rag_result.get("cited_sources") or []
    if not evidence or not cited_pairs:
        return []

    sources: list[ChatSource] = []
    seen: set[tuple[str, int, str]] = set()

    for cited_source, cited_page in cited_pairs:
        matched_item = None
        for item in evidence:
            meta = item.get("metadata") or {}
            item_page = meta.get("page_number")
            item_source = meta.get("source")
            item_doc_name = meta.get("document_name")
            if item_page == cited_page and cited_source in {item_source, item_doc_name}:
                matched_item = item
                break

        if matched_item is None:
            continue

        meta = matched_item.get("metadata") or {}
        doc_id = str(meta.get("doc_id") or "")
        doc_name = str(
            meta.get("document_name") or meta.get("source") or cited_source
        )
        chunk_id = str(matched_item.get("id") or "")
        if not doc_id or not chunk_id:
            continue

        key = (doc_id, int(cited_page), chunk_id)
        if key in seen:
            continue
        seen.add(key)

        sources.append(
            ChatSource(
                document_id=doc_id,
                document_name=doc_name,
                page_number=int(cited_page),
                chunk_id=chunk_id,
            )
        )

    return sources


def _execute_chat_sync(
    runtime: BackendRuntime, payload: ChatRequest
) -> ChatResponse:
    if runtime.embedding_model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Embedding model is not loaded.",
        )

    with runtime.store_lock:
        if payload.doc_id is not None:
            get_document_details(runtime.collection, payload.doc_id)
        collection_count = runtime.collection.count()

    if collection_count == 0:
        return ChatResponse(
            answer=INSUFFICIENT_EVIDENCE_MESSAGE,
            answered=False,
            sources=[],
            doc_id=payload.doc_id,
        )

    if runtime.reranker_model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Cross-Encoder reranker model is unavailable. Verify the local model cache.",
        )

    bm25_index = runtime.get_bm25_index()
    document_ids = [payload.doc_id] if payload.doc_id else None

    rag_result = run_rag_query(
        query=payload.message,
        collection=runtime.collection,
        model=runtime.embedding_model,
        n_results=runtime.config.top_k,
        retrieval_mode="hybrid-rerank",
        document_ids=document_ids,
        hybrid_candidate_k=runtime.config.hybrid_candidate_k,
        rrf_k=runtime.config.rrf_k,
        bm25_index=bm25_index,
        reranker_model=runtime.reranker_model,
        rerank_candidate_k=runtime.config.rerank_candidate_k,
        rerank_batch_size=runtime.config.rerank_batch_size,
        answer_fn=runtime.answer_fn,
    )

    answer_text = rag_result["answer"]
    has_answer = bool(rag_result["answered"]) and not is_abstention_answer(answer_text)
    verified_sources = _build_verified_sources(rag_result) if has_answer else []

    return ChatResponse(
        answer=answer_text,
        answered=has_answer,
        sources=verified_sources,
        doc_id=payload.doc_id,
    )


@router.post("/chat", response_model=ChatResponse)
async def chat_with_documents(
    payload: ChatRequest,
    runtime: BackendRuntime = Depends(get_runtime),
) -> ChatResponse:
    """Answer user questions over all or a single selected PDF using hybrid-rerank RAG."""
    try:
        return await run_in_threadpool(_execute_chat_sync, runtime, payload)
    except HTTPException:
        raise
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except RerankerLoadError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Cross-Encoder reranker model is unavailable.",
        ) from exc
    except (requests.RequestException, RuntimeError) as exc:
        logger.warning("Chat generation failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Local LLM service (Ollama) is unavailable or failed to generate a response.",
        ) from exc

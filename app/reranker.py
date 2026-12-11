from sentence_transformers import CrossEncoder

from app.config import DEFAULT_CONFIG
from app.hybrid_search import (
    _populate_missing_cosine_distances,
    build_where_filter,
    hybrid_search_chunks,
)

DEFAULT_RERANKER_MODEL = DEFAULT_CONFIG.reranker_model_name


class RerankerLoadError(RuntimeError):
    """Raised explicitly when the Cross-Encoder reranker model cannot be loaded."""


def load_reranker_model(
    model_name: str = DEFAULT_RERANKER_MODEL,
    max_length: int = 512,
    local_files_only: bool = False,
    loader_cls=CrossEncoder,
):
    """Load a local multilingual Cross-Encoder model without silent fallback.

    Prefers cached local files first; raises RerankerLoadError with clear diagnostics
    if loading fails rather than silently degrading retrieval behavior.
    """
    cleaned_name = (model_name or "").strip()
    if not cleaned_name:
        raise ValueError("Reranker model_name cannot be empty.")

    try:
        return loader_cls(
            cleaned_name,
            max_length=max_length,
            local_files_only=True,
        )
    except Exception as local_exc:
        if local_files_only:
            raise RerankerLoadError(
                f"Failed to load local Cross-Encoder model '{cleaned_name}': {local_exc}. "
                "Download the model first or allow network access."
            ) from local_exc

        try:
            return loader_cls(cleaned_name, max_length=max_length)
        except Exception as remote_exc:
            raise RerankerLoadError(
                f"Failed to load Cross-Encoder model '{cleaned_name}': {remote_exc}. "
                "Ensure the model is cached locally or accessible on HuggingFace."
            ) from remote_exc


def build_query_chunk_pairs(
    query: str,
    candidates: list[dict],
) -> list[tuple[str, str]]:
    """Construct (query, chunk_text) pairs for Cross-Encoder scoring."""
    cleaned_query = (query or "").strip()
    if not cleaned_query or not candidates:
        return []
    return [(cleaned_query, candidate.get("text") or "") for candidate in candidates]


def _predict_scores(reranker_model, pairs: list[tuple[str, str]], batch_size: int):
    """Invoke reranker.predict cleanly, handling minimal mocks that omit optional kwargs."""
    try:
        scores = reranker_model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
        )
    except TypeError:
        scores = reranker_model.predict(pairs)

    return scores.tolist() if hasattr(scores, "tolist") else list(scores)


def rerank_candidates(
    query: str,
    candidates: list[dict],
    reranker_model,
    top_k: int | None = 5,
    batch_size: int = DEFAULT_CONFIG.rerank_batch_size,
) -> list[dict]:
    """Score (query, candidate) pairs with Cross-Encoder and return top_k sorted descending."""
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be greater than 0.")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")
    if reranker_model is None:
        raise RerankerLoadError("Cross-Encoder reranker model is not loaded.")

    pairs = build_query_chunk_pairs(query, candidates)
    if not pairs:
        return []

    raw_scores = _predict_scores(reranker_model, pairs, batch_size=batch_size)
    if len(raw_scores) != len(candidates):
        raise RuntimeError(
            f"Reranker returned {len(raw_scores)} scores for {len(candidates)} candidates."
        )

    scored_items: list[tuple[float, int, dict]] = []
    for orig_idx, (candidate, score) in enumerate(zip(candidates, raw_scores)):
        enriched = dict(candidate)
        if "metadata" in candidate and candidate["metadata"] is not None:
            enriched["metadata"] = dict(candidate["metadata"])
        else:
            enriched["metadata"] = {}
        enriched["rrf_rank"] = orig_idx + 1
        enriched["rerank_score"] = float(score)
        scored_items.append((float(score), orig_idx, enriched))

    scored_items.sort(key=lambda item: (-item[0], item[1]))
    reranked = [item[2] for item in scored_items]

    if top_k is not None:
        return reranked[:top_k]
    return reranked


def hybrid_rerank_search_chunks(
    query: str,
    query_embedding,
    collection,
    reranker_model=None,
    n_results: int = DEFAULT_CONFIG.top_k,
    hybrid_candidate_k: int = DEFAULT_CONFIG.hybrid_candidate_k,
    rerank_candidate_k: int = DEFAULT_CONFIG.rerank_candidate_k,
    rrf_k: int = DEFAULT_CONFIG.rrf_k,
    batch_size: int = DEFAULT_CONFIG.rerank_batch_size,
    bm25_index=None,
    where: dict | None = None,
    document_ids: str | list[str] | tuple[str, ...] | set[str] | None = None,
) -> dict:
    """Run Hybrid Search (Dense + BM25 + RRF) over a wide pool and rerank via Cross-Encoder."""
    if n_results <= 0:
        raise ValueError("n_results must be greater than 0.")
    if rerank_candidate_k <= 0:
        raise ValueError("rerank_candidate_k must be greater than 0.")

    active_reranker = (
        reranker_model if reranker_model is not None else load_reranker_model()
    )

    cleaned_query = (query or "").strip()
    if not cleaned_query or collection.count() == 0:
        return {
            "evidence": [],
            "rrf_candidates": [],
            "dense_results": [],
            "bm25_results": [],
            "raw_top_distance": None,
        }

    _, is_empty = build_where_filter(document_ids=document_ids, where=where)
    if is_empty:
        return {
            "evidence": [],
            "rrf_candidates": [],
            "dense_results": [],
            "bm25_results": [],
            "raw_top_distance": None,
        }

    pool_k = max(rerank_candidate_k, n_results)
    fetch_k = max(hybrid_candidate_k, pool_k)

    hybrid_out = hybrid_search_chunks(
        query=cleaned_query,
        query_embedding=query_embedding,
        collection=collection,
        n_results=pool_k,
        candidate_k=fetch_k,
        rrf_k=rrf_k,
        bm25_index=bm25_index,
        where=where,
        document_ids=document_ids,
    )

    rrf_candidates = hybrid_out["evidence"]
    reranked = rerank_candidates(
        query=cleaned_query,
        candidates=rrf_candidates,
        reranker_model=active_reranker,
        top_k=n_results,
        batch_size=batch_size,
    )
    _populate_missing_cosine_distances(reranked, query_embedding, collection)

    return {
        "evidence": reranked,
        "rrf_candidates": rrf_candidates,
        "dense_results": hybrid_out["dense_results"],
        "bm25_results": hybrid_out["bm25_results"],
        "raw_top_distance": hybrid_out["raw_top_distance"],
    }

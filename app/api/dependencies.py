import logging
import threading
from pathlib import Path
from typing import Callable

from fastapi import Request

from app.config import DEFAULT_CONFIG, AppConfig
from app.embedding import load_embedding_model
from app.hybrid_search import BM25Index
from app.reranker import RerankerLoadError, load_reranker_model
from app.vector_store import create_vector_store

logger = logging.getLogger(__name__)


class BackendRuntime:
    """Thread-safe singleton container holding models, ChromaDB collection, and BM25 cache."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        collection=None,
        embedding_model=None,
        reranker_model=None,
        answer_fn: Callable | None = None,
        summary_llm_fn: Callable | None = None,
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        self.upload_dir = Path(self.config.upload_dir)
        self.collection = collection
        self.embedding_model = embedding_model
        self.reranker_model = reranker_model
        self.reranker_error: str | None = None
        self.answer_fn = answer_fn
        self.summary_llm_fn = summary_llm_fn
        self.store_lock = threading.RLock()
        self._bm25_index: BM25Index | None = None
        self._bm25_dirty: bool = True

    def startup(self, load_models: bool = True) -> None:
        """Initialize storage directory, ChromaDB collection, and singleton ML models."""
        self.upload_dir.mkdir(parents=True, exist_ok=True)

        if self.collection is None:
            self.collection = create_vector_store(
                persist_directory=self.config.db_path,
                collection_name=self.config.collection_name,
            )

        if load_models:
            if self.embedding_model is None:
                self.embedding_model = load_embedding_model(
                    self.config.embedding_model_name
                )
            if self.reranker_model is None:
                try:
                    self.reranker_model = load_reranker_model(
                        self.config.reranker_model_name
                    )
                    self.reranker_error = None
                except RerankerLoadError as exc:
                    self.reranker_model = None
                    self.reranker_error = str(exc)
                    logger.warning(
                        "Cross-Encoder reranker could not be loaded at startup: %s", exc
                    )

        self.invalidate_bm25()

    def invalidate_bm25(self) -> None:
        """Mark the cached BM25 index dirty after collection writes or deletions."""
        with self.store_lock:
            self._bm25_index = None
            self._bm25_dirty = True

    def get_bm25_index(self) -> BM25Index:
        """Return an up-to-date collection-wide BM25 index snapshot."""
        with self.store_lock:
            if self._bm25_dirty or self._bm25_index is None:
                self._bm25_index = BM25Index.from_collection(self.collection)
                self._bm25_dirty = False
            return self._bm25_index


def get_runtime(request: Request) -> BackendRuntime:
    """FastAPI dependency returning the singleton BackendRuntime from app.state."""
    return request.app.state.runtime

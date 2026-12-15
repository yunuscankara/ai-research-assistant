import os
from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    """Centralized configuration for the AI Research Assistant RAG pipeline."""

    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL_NAME", "paraphrase-multilingual-MiniLM-L12-v2"
    )
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    ollama_timeout: int = int(os.getenv("OLLAMA_TIMEOUT", "180"))
    ollama_temperature: float = float(os.getenv("OLLAMA_TEMPERATURE", "0.1"))
    db_path: str = os.getenv("CHROMA_DB_PATH", "./chroma_db")
    collection_name: str = os.getenv(
        "CHROMA_COLLECTION_NAME", "research_documents"
    )
    chunk_size: int = int(os.getenv("RAG_CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "100"))
    embedding_batch_size: int = int(os.getenv("RAG_EMBEDDING_BATCH_SIZE", "32"))
    max_pdf_size_mb: float = float(os.getenv("RAG_MAX_PDF_SIZE_MB", "50"))
    max_pdf_pages: int = int(os.getenv("RAG_MAX_PDF_PAGES", "500"))
    top_k: int = int(os.getenv("RAG_TOP_K", "5"))
    max_distance: float = float(os.getenv("RAG_MAX_DISTANCE", "0.50"))
    retrieval_mode: str = os.getenv("RAG_RETRIEVAL_MODE", "dense")
    hybrid_candidate_k: int = int(os.getenv("RAG_HYBRID_CANDIDATE_K", "20"))
    rrf_k: int = int(os.getenv("RAG_RRF_K", "60"))
    reranker_model_name: str = os.getenv(
        "RERANKER_MODEL_NAME", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    )
    rerank_candidate_k: int = int(os.getenv("RAG_RERANK_CANDIDATE_K", "15"))
    rerank_batch_size: int = int(os.getenv("RAG_RERANK_BATCH_SIZE", "8"))
    golden_dataset_path: str = os.getenv(
        "GOLDEN_DATASET_PATH", "eval/golden_dataset.json"
    )
    eval_results_path: str = os.getenv(
        "EVAL_RESULTS_PATH", "eval/results/evaluation_report.json"
    )
    upload_dir: str = os.getenv("RAG_UPLOAD_DIR", "./data/uploads")
    cors_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv(
            "RAG_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
        ).split(",")
        if origin.strip()
    )


DEFAULT_CONFIG = AppConfig()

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
    db_path: str = os.getenv("CHROMA_DB_PATH", "./chroma_db")
    collection_name: str = os.getenv(
        "CHROMA_COLLECTION_NAME", "research_documents"
    )
    chunk_size: int = int(os.getenv("RAG_CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "100"))
    top_k: int = int(os.getenv("RAG_TOP_K", "5"))
    max_distance: float = float(os.getenv("RAG_MAX_DISTANCE", "0.50"))
    golden_dataset_path: str = os.getenv(
        "GOLDEN_DATASET_PATH", "eval/golden_dataset.json"
    )
    eval_results_path: str = os.getenv(
        "EVAL_RESULTS_PATH", "eval/results/evaluation_report.json"
    )


DEFAULT_CONFIG = AppConfig()

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import DEFAULT_CONFIG

MODEL_NAME = DEFAULT_CONFIG.embedding_model_name


def load_embedding_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """Load the multilingual embedding model, preferring local cache when available."""
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


def generate_embeddings(
    texts: list[str],
    model: SentenceTransformer,
    batch_size: int = DEFAULT_CONFIG.embedding_batch_size,
):
    """Convert text chunks into L2-normalized numerical vectors in bounded batches."""
    if not texts:
        raise ValueError("Cannot generate embeddings for an empty text list.")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")

    if len(texts) <= batch_size:
        return model.encode(
            texts,
            normalize_embeddings=True,
        )

    batches = [
        model.encode(texts[start : start + batch_size], normalize_embeddings=True)
        for start in range(0, len(texts), batch_size)
    ]
    return np.vstack(batches)
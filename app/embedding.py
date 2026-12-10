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
):
    """Convert text chunks into L2-normalized numerical vectors."""
    if not texts:
        raise ValueError("Cannot generate embeddings for an empty text list.")

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
    )

    return embeddings
from sentence_transformers import SentenceTransformer


MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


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
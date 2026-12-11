import math
import re
from collections import Counter

from app.vector_store import filter_results_by_distance, search_similar_chunks

_APOSTROPHE_CHARS_RE = re.compile(r"[’‘`]")
_TURKISH_APOSTROPHE_SUFFIX_RE = re.compile(r"([a-zçğıöşü0-9]+)'[a-zçğıöşü]+")
_TOKEN_RE = re.compile(r"[a-zçğıöşü0-9]+")

# Lightweight function/interrogative stopwords to prevent meaningless BM25 hits on out-of-domain queries.
_TURKISH_BM25_STOPWORDS = frozenset(
    {
        "acaba",
        "ama",
        "ancak",
        "artık",
        "aslında",
        "ayrıca",
        "bazı",
        "belki",
        "ben",
        "beni",
        "benim",
        "bile",
        "bir",
        "birçok",
        "biri",
        "birkaç",
        "birşey",
        "biz",
        "bize",
        "bizi",
        "bizim",
        "böyle",
        "böylece",
        "bu",
        "buna",
        "bunda",
        "bundan",
        "bunlar",
        "bunları",
        "bunun",
        "burada",
        "bütün",
        "çoğu",
        "çok",
        "çünkü",
        "da",
        "daha",
        "dahi",
        "de",
        "defa",
        "diğer",
        "diye",
        "dolayı",
        "en",
        "fakat",
        "gibi",
        "göre",
        "hangi",
        "hangisi",
        "hatta",
        "hem",
        "henüz",
        "hep",
        "hepsi",
        "her",
        "herhangi",
        "hiç",
        "için",
        "ile",
        "ilgili",
        "ise",
        "işte",
        "kadar",
        "karşı",
        "kendi",
        "kendine",
        "kendini",
        "ki",
        "kim",
        "kime",
        "kimi",
        "kimdir",
        "mı",
        "mi",
        "mu",
        "mü",
        "mıdır",
        "midir",
        "nasıl",
        "ne",
        "neden",
        "nedir",
        "neler",
        "nelerdir",
        "nerede",
        "nereye",
        "niçin",
        "niye",
        "o",
        "olan",
        "olarak",
        "oldu",
        "olduğu",
        "olup",
        "olur",
        "ona",
        "onlar",
        "onların",
        "onu",
        "onun",
        "oysa",
        "pek",
        "rağmen",
        "sadece",
        "sanki",
        "siz",
        "size",
        "sizin",
        "sonra",
        "şey",
        "şimdi",
        "şöyle",
        "şu",
        "şuna",
        "şunda",
        "şundan",
        "şunlar",
        "şunun",
        "tarafından",
        "tüm",
        "üzere",
        "var",
        "ve",
        "veya",
        "ya",
        "yani",
        "yok",
        "zaten",
    }
)


def normalize_turkish_text(text: str) -> str:
    """Normalize Turkish casing and apostrophes while preserving Turkish characters."""
    if not text:
        return ""
    lowered = text.replace("İ", "i").replace("I", "ı").lower()
    lowered = _APOSTROPHE_CHARS_RE.sub("'", lowered)
    return lowered


def tokenize_turkish(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize Turkish text into lowercase terms, handling punctuation and apostrophes."""
    normalized = normalize_turkish_text(text)
    if not normalized.strip():
        return []

    # Strip Turkish inflectional suffixes attached after apostrophes (e.g., "Tablo 1'e" -> "Tablo 1",
    # "KVKK'nın" -> "kvkk", "Kanun'un" -> "kanun") without applying aggressive stemming.
    without_apostrophe_suffixes = _TURKISH_APOSTROPHE_SUFFIX_RE.sub(r"\1", normalized)
    raw_tokens = _TOKEN_RE.findall(without_apostrophe_suffixes)

    tokens: list[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in _TURKISH_BM25_STOPWORDS:
            continue
        if len(tok) >= 2 or tok.isdigit():
            tokens.append(tok)
    return tokens


def build_where_filter(
    document_ids: str | list[str] | tuple[str, ...] | set[str] | None = None,
    where: dict | None = None,
) -> tuple[dict | None, bool]:
    """Combine optional document IDs and an arbitrary Chroma-style where filter.

    Returns (resolved_where, is_empty_selection). If is_empty_selection is True,
    callers must return zero results immediately instead of running an unfiltered query.
    """
    clauses: list[dict] = []

    if document_ids is not None:
        if isinstance(document_ids, str):
            doc_id_list = [document_ids]
        else:
            doc_id_list = sorted({str(doc_id) for doc_id in document_ids if str(doc_id)})
        if not doc_id_list:
            return None, True
        if len(doc_id_list) == 1:
            clauses.append({"doc_id": doc_id_list[0]})
        else:
            clauses.append({"doc_id": {"$in": doc_id_list}})

    if where is not None:
        clauses.append(where)

    if not clauses:
        return None, False
    if len(clauses) == 1:
        return clauses[0], False
    return {"$and": clauses}, False


def matches_where_filter(metadata: dict | None, where: dict | None) -> bool:
    """Evaluate a Chroma-style metadata filter against a chunk's metadata dictionary."""
    if where is None:
        return True

    meta = metadata or {}
    for key, condition in where.items():
        if key == "$and":
            if not all(matches_where_filter(meta, sub) for sub in condition):
                return False
        elif key == "$or":
            if not any(matches_where_filter(meta, sub) for sub in condition):
                return False
        elif isinstance(condition, dict):
            val = meta.get(key)
            for op, expected in condition.items():
                if op == "$eq" and val != expected:
                    return False
                elif op == "$ne" and val == expected:
                    return False
                elif op == "$in" and val not in expected:
                    return False
                elif op == "$nin" and val in expected:
                    return False
        else:
            if meta.get(key) != condition:
                return False
    return True


class BM25Index:
    """Pure-Python Okapi BM25 index over chunk records with metadata preservation."""

    def __init__(
        self,
        records: list[dict],
        k1: float = 1.5,
        b: float = 0.75,
        remove_stopwords: bool = True,
    ) -> None:
        if k1 <= 0:
            raise ValueError("BM25 k1 must be greater than 0.")
        if not 0.0 <= b <= 1.0:
            raise ValueError("BM25 b must be between 0.0 and 1.0.")

        self.k1 = k1
        self.b = b
        self.remove_stopwords = remove_stopwords
        self.records: list[dict] = []
        self.doc_term_freqs: list[Counter[str]] = []
        self.doc_lengths: list[int] = []
        self.doc_freqs: Counter[str] = Counter()

        for record in records:
            text = record.get("text") or ""
            tokens = tokenize_turkish(text, remove_stopwords=self.remove_stopwords)
            tf = Counter(tokens)
            self.records.append(
                {
                    "id": record["id"],
                    "text": text,
                    "metadata": dict(record.get("metadata") or {}),
                }
            )
            self.doc_term_freqs.append(tf)
            self.doc_lengths.append(len(tokens))
            for term in tf:
                self.doc_freqs[term] += 1

        self.num_docs = len(self.records)
        self.avgdl = (
            sum(self.doc_lengths) / self.num_docs if self.num_docs > 0 else 0.0
        )

    @classmethod
    def from_collection(
        cls,
        collection,
        where: dict | None = None,
        document_ids: str | list[str] | tuple[str, ...] | set[str] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> "BM25Index":
        """Build a scoped BM25Index from chunks stored in a ChromaDB collection."""
        resolved_where, is_empty = build_where_filter(
            document_ids=document_ids, where=where
        )
        if is_empty or collection.count() == 0:
            return cls([], k1=k1, b=b)

        get_kwargs: dict = {"include": ["documents", "metadatas"]}
        if resolved_where is not None:
            get_kwargs["where"] = resolved_where

        raw = collection.get(**get_kwargs)
        ids = raw.get("ids") or []
        docs = raw.get("documents") or []
        metas = raw.get("metadatas") or [{} for _ in ids]

        records = [
            {
                "id": chunk_id,
                "text": doc_text or "",
                "metadata": meta or {},
            }
            for chunk_id, doc_text, meta in zip(ids, docs, metas)
        ]
        return cls(records, k1=k1, b=b)

    def _idf(self, term: str) -> float:
        df = self.doc_freqs.get(term, 0)
        if df == 0 or self.num_docs == 0:
            return 0.0
        # Lucene-style positive BM25 IDF prevents negative scores on small corpora.
        return math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))

    def score_document(self, doc_idx: int, query_tokens: list[str]) -> float:
        """Compute BM25 score for a single document index."""
        dl = self.doc_lengths[doc_idx]
        if dl == 0 or self.avgdl == 0.0 or not query_tokens:
            return 0.0

        tf_map = self.doc_term_freqs[doc_idx]
        score = 0.0
        norm_factor = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))

        for term in query_tokens:
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            idf = self._idf(term)
            score += idf * ((tf * (self.k1 + 1.0)) / (tf + norm_factor))
        return score

    def search(
        self,
        query: str,
        top_k: int = 20,
        where: dict | None = None,
        document_ids: str | list[str] | tuple[str, ...] | set[str] | None = None,
    ) -> list[dict]:
        """Search the BM25 index and return scored chunks ordered highest-first."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")
        if not query or not query.strip() or self.num_docs == 0:
            return []

        resolved_where, is_empty = build_where_filter(
            document_ids=document_ids, where=where
        )
        if is_empty:
            return []

        query_tokens = tokenize_turkish(query, remove_stopwords=self.remove_stopwords)
        if not query_tokens:
            return []

        # Deduplicate repeated query terms via Counter only if we weigh repeat query tokens;
        # standard BM25 preserves query token multiplicity or unique terms consistently.
        scored: list[dict] = []
        for idx, record in enumerate(self.records):
            if resolved_where is not None and not matches_where_filter(
                record["metadata"], resolved_where
            ):
                continue
            bm25_score = self.score_document(idx, query_tokens)
            if bm25_score <= 0.0:
                continue
            scored.append(
                {
                    "id": record["id"],
                    "text": record["text"],
                    "metadata": dict(record["metadata"]),
                    "bm25_score": float(bm25_score),
                }
            )

        scored.sort(key=lambda item: (-item["bm25_score"], item["id"]))
        return scored[:top_k]


def reciprocal_rank_fusion(
    dense_results: list[dict],
    bm25_results: list[dict],
    k: int = 60,
    top_k: int | None = None,
) -> list[dict]:
    """Fuse ranked Dense and BM25 result lists via Reciprocal Rank Fusion: Σ 1 / (k + rank)."""
    if k < 0:
        raise ValueError("RRF constant k cannot be negative.")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be greater than 0.")

    fused: dict[str, dict] = {}

    for rank, item in enumerate(dense_results, start=1):
        chunk_id = item["id"]
        rrf_contrib = 1.0 / (k + rank)
        entry = fused.setdefault(
            chunk_id,
            {
                "id": chunk_id,
                "text": item.get("text", ""),
                "metadata": dict(item.get("metadata") or {}),
                "distance": item.get("distance"),
                "bm25_score": None,
                "dense_rank": None,
                "bm25_rank": None,
                "rrf_score": 0.0,
            },
        )
        entry["rrf_score"] += rrf_contrib
        entry["dense_rank"] = rank
        if item.get("distance") is not None:
            entry["distance"] = float(item["distance"])

    for rank, item in enumerate(bm25_results, start=1):
        chunk_id = item["id"]
        rrf_contrib = 1.0 / (k + rank)
        entry = fused.setdefault(
            chunk_id,
            {
                "id": chunk_id,
                "text": item.get("text", ""),
                "metadata": dict(item.get("metadata") or {}),
                "distance": item.get("distance"),
                "bm25_score": None,
                "dense_rank": None,
                "bm25_rank": None,
                "rrf_score": 0.0,
            },
        )
        entry["rrf_score"] += rrf_contrib
        entry["bm25_rank"] = rank
        if item.get("bm25_score") is not None:
            entry["bm25_score"] = float(item["bm25_score"])
        if not entry["text"] and item.get("text"):
            entry["text"] = item["text"]
        if not entry["metadata"] and item.get("metadata"):
            entry["metadata"] = dict(item["metadata"])

    ranked = sorted(
        fused.values(),
        key=lambda item: (
            -item["rrf_score"],
            min(
                item["dense_rank"] if item["dense_rank"] is not None else float("inf"),
                item["bm25_rank"] if item["bm25_rank"] is not None else float("inf"),
            ),
            item["id"],
        ),
    )

    if top_k is not None:
        return ranked[:top_k]
    return ranked


def hybrid_search_chunks(
    query: str,
    query_embedding,
    collection,
    n_results: int = 5,
    candidate_k: int = 20,
    rrf_k: int = 60,
    bm25_index: BM25Index | None = None,
    where: dict | None = None,
    document_ids: str | list[str] | tuple[str, ...] | set[str] | None = None,
) -> dict:
    """Run Dense + BM25 search scoped to the same documents and fuse via RRF."""
    if n_results <= 0:
        raise ValueError("n_results must be greater than 0.")
    if candidate_k <= 0:
        raise ValueError("candidate_k must be greater than 0.")
    if rrf_k < 0:
        raise ValueError("rrf_k cannot be negative.")

    cleaned_query = query.strip()
    if not cleaned_query or collection.count() == 0:
        return {
            "evidence": [],
            "dense_results": [],
            "bm25_results": [],
            "raw_top_distance": None,
        }

    resolved_where, is_empty = build_where_filter(
        document_ids=document_ids, where=where
    )
    if is_empty:
        return {
            "evidence": [],
            "dense_results": [],
            "bm25_results": [],
            "raw_top_distance": None,
        }

    fetch_k = max(candidate_k, n_results)
    raw_dense = search_similar_chunks(
        query_embedding=query_embedding,
        collection=collection,
        n_results=fetch_k,
        max_distance=None,
        where=resolved_where,
    )
    dense_results = filter_results_by_distance(raw_dense, max_distance=None)
    raw_top_distance = dense_results[0]["distance"] if dense_results else None

    active_bm25 = bm25_index or BM25Index.from_collection(
        collection,
        where=resolved_where,
    )
    bm25_results = active_bm25.search(
        cleaned_query,
        top_k=fetch_k,
        where=resolved_where if bm25_index is not None else None,
    )

    fused = reciprocal_rank_fusion(
        dense_results=dense_results,
        bm25_results=bm25_results,
        k=rrf_k,
        top_k=n_results,
    )
    _populate_missing_cosine_distances(fused, query_embedding, collection)

    return {
        "evidence": fused,
        "dense_results": dense_results,
        "bm25_results": bm25_results,
        "raw_top_distance": raw_top_distance,
    }


def filter_hybrid_evidence(
    candidates: list[dict],
    raw_top_distance: float | None,
    max_distance: float | None,
) -> list[dict]:
    """Filter hybrid/reranked candidates while keeping BM25-rescued hits on in-domain queries."""
    if max_distance is None:
        return list(candidates)
    if max_distance < 0:
        raise ValueError("max_distance cannot be negative.")

    any_dense_within_threshold = (
        raw_top_distance is not None and raw_top_distance <= max_distance
    )
    return [
        item
        for item in candidates
        if (item.get("distance") is not None and item["distance"] <= max_distance)
        or (item.get("bm25_rank") is not None and any_dense_within_threshold)
    ]


def _cosine_distance(vec_a, vec_b) -> float:
    """Compute Chroma-compatible cosine distance: 1 - cosine_similarity."""
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(float(a) * float(a) for a in vec_a))
    norm_b = math.sqrt(sum(float(b) * float(b) for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    similarity = max(-1.0, min(1.0, dot / (norm_a * norm_b)))
    return float(1.0 - similarity)


def _populate_missing_cosine_distances(
    items: list[dict],
    query_embedding,
    collection,
) -> None:
    """Fill cosine distances for BM25-only top results that fell outside Dense top-K."""
    missing_ids = [item["id"] for item in items if item.get("distance") is None]
    if not missing_ids:
        return

    fetched = collection.get(ids=missing_ids, include=["embeddings"])
    fetched_ids = fetched.get("ids") or []
    fetched_embeddings = fetched.get("embeddings")
    if fetched_embeddings is None:
        return

    query_vec = (
        query_embedding.tolist()
        if hasattr(query_embedding, "tolist")
        else list(query_embedding)
    )
    distance_by_id = {
        chunk_id: _cosine_distance(query_vec, emb)
        for chunk_id, emb in zip(fetched_ids, fetched_embeddings)
        if emb is not None
    }
    for item in items:
        if item.get("distance") is None and item["id"] in distance_by_id:
            item["distance"] = distance_by_id[item["id"]]

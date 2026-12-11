import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pymupdf

from app.reranker import (
    RerankerLoadError,
    build_query_chunk_pairs,
    hybrid_rerank_search_chunks,
    load_reranker_model,
    rerank_candidates,
)
from app.vector_store import add_chunks_to_store, build_document_id, create_vector_store
from main import INSUFFICIENT_EVIDENCE_MESSAGE, _parse_args, index_document, run_rag_query


def _unit_vector(values: list[float]) -> np.ndarray:
    arr = np.array(values, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def _create_pdf(path: Path, pages_text: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


class _FakeEmbeddingModel:
    """Deterministic embedding model for offline unit tests."""

    def encode(self, texts, normalize_embeddings=True):
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "tablo" in lowered or "uzay" in lowered or "mars" in lowered:
                vec = _unit_vector([1.0, 0.0, 0.0])
            elif "tarım" in lowered or "bütçe" in lowered:
                vec = _unit_vector([0.0, 1.0, 0.0])
            else:
                vec = _unit_vector([0.0, 0.0, 1.0])
            vectors.append(vec)
        return np.stack(vectors)


class _FakeCrossEncoder:
    """Mock Cross-Encoder scoring candidates based on target keywords."""

    def __init__(self, target_keyword: str = "hedef"):
        self.target_keyword = target_keyword.lower()
        self.last_pairs = None

    def predict(self, pairs, batch_size: int = 8, show_progress_bar: bool = False):
        self.last_pairs = list(pairs)
        scores = []
        for query, chunk_text in pairs:
            text_l = chunk_text.lower()
            score = 0.1
            if self.target_keyword in text_l:
                score += 5.0
            if "yöntem" in text_l and "yöntem" in query.lower():
                score += 1.5
            scores.append(score)
        return np.array(scores, dtype=np.float32)


class TestReranker(unittest.TestCase):
    def test_load_reranker_model_prefers_local_cache_and_raises_on_failure(self):
        fake_instance = MagicMock()
        mock_cls = MagicMock(side_effect=[RuntimeError("not cached"), fake_instance])

        loaded = load_reranker_model(
            "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
            local_files_only=False,
            loader_cls=mock_cls,
        )
        self.assertIs(loaded, fake_instance)
        self.assertEqual(mock_cls.call_count, 2)
        self.assertTrue(mock_cls.call_args_list[0].kwargs["local_files_only"])

        failing_cls = MagicMock(side_effect=OSError("offline and missing"))
        with self.assertRaises(RerankerLoadError) as ctx:
            load_reranker_model(
                "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                local_files_only=True,
                loader_cls=failing_cls,
            )
        self.assertIn("Failed to load", str(ctx.exception))

        with self.assertRaises(ValueError):
            load_reranker_model("   ", loader_cls=mock_cls)

    def test_build_query_chunk_pairs_and_empty_inputs(self):
        self.assertEqual(build_query_chunk_pairs("", [{"text": "abc"}]), [])
        self.assertEqual(build_query_chunk_pairs("   ", [{"text": "abc"}]), [])
        self.assertEqual(build_query_chunk_pairs("Soru?", []), [])

        pairs = build_query_chunk_pairs(
            "  Tablo 2 yöntemleri nelerdir?  ",
            [{"text": "Parça 1"}, {"text": "Parça 2"}],
        )
        self.assertEqual(
            pairs,
            [
                ("Tablo 2 yöntemleri nelerdir?", "Parça 1"),
                ("Tablo 2 yöntemleri nelerdir?", "Parça 2"),
            ],
        )

    def test_rerank_promotes_deep_candidate_to_top5_and_preserves_metadata(self):
        candidates = [
            {
                "id": f"c_{i}",
                "text": (
                    "Tablo 2 hedef Büyük Dil Modelleri yöntemleri listesi."
                    if i == 11
                    else f"Genel bağlam parçası {i}."
                ),
                "metadata": {
                    "doc_id": "doc_kvkk",
                    "source": "sample.pdf",
                    "page_number": 12 if i == 11 else i,
                    "chunk_index": i,
                },
                "distance": 0.45 if i != 11 else None,
                "rrf_score": 0.03 - i * 0.001,
            }
            for i in range(1, 16)
        ]
        reranker = _FakeCrossEncoder(target_keyword="hedef")
        top5 = rerank_candidates(
            "Tablo 2 yöntemleri nelerdir?",
            candidates,
            reranker_model=reranker,
            top_k=5,
        )

        self.assertEqual(len(reranker.last_pairs), 15)
        self.assertEqual(len(top5), 5)
        # Candidate #11 must move straight to rank 1 with full metadata intact.
        self.assertEqual(top5[0]["id"], "c_11")
        self.assertEqual(top5[0]["rrf_rank"], 11)
        self.assertEqual(top5[0]["metadata"]["page_number"], 12)
        self.assertEqual(top5[0]["metadata"]["source"], "sample.pdf")
        self.assertEqual(top5[0]["metadata"]["doc_id"], "doc_kvkk")
        self.assertGreater(top5[0]["rerank_score"], top5[1]["rerank_score"])

    def test_rerank_handles_empty_query_and_empty_candidates_safely(self):
        reranker = _FakeCrossEncoder()
        self.assertEqual(rerank_candidates("", [{"id": "c1", "text": "a"}], reranker), [])
        self.assertEqual(rerank_candidates("   ", [{"id": "c1", "text": "a"}], reranker), [])
        self.assertEqual(rerank_candidates("Soru?", [], reranker), [])

    def test_document_isolation_preserved_in_hybrid_rerank_mode(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            col = create_vector_store(persist_directory=tmp_dir, collection_name="rerank_iso")
            doc_a_id = build_document_id("a.pdf", "hash_a")
            doc_b_id = build_document_id("b.pdf", "hash_b")

            add_chunks_to_store(
                [{"text": "Belge A özel hedef veri.", "page_number": 4, "source": "a.pdf"}],
                np.stack([_unit_vector([1.0, 0.0, 0.0])]),
                col,
                source="a.pdf",
                doc_hash="hash_a",
                source_path="a.pdf",
            )
            add_chunks_to_store(
                [{"text": "Belge B hedef veri.", "page_number": 9, "source": "b.pdf"}],
                np.stack([_unit_vector([0.99, 0.01, 0.0])]),
                col,
                source="b.pdf",
                doc_hash="hash_b",
                source_path="b.pdf",
            )

            out_a = hybrid_rerank_search_chunks(
                query="hedef veri",
                query_embedding=_unit_vector([1.0, 0.0, 0.0]),
                collection=col,
                reranker_model=_FakeCrossEncoder("belge a"),
                n_results=5,
                document_ids=[doc_a_id],
            )
            self.assertEqual(len(out_a["evidence"]), 1)
            self.assertEqual(out_a["evidence"][0]["metadata"]["source"], "a.pdf")
            self.assertEqual(out_a["evidence"][0]["metadata"]["doc_id"], doc_a_id)
            self.assertEqual(out_a["evidence"][0]["metadata"]["page_number"], 4)

            out_empty = hybrid_rerank_search_chunks(
                query="hedef veri",
                query_embedding=_unit_vector([1.0, 0.0, 0.0]),
                collection=col,
                reranker_model=_FakeCrossEncoder("hedef"),
                document_ids=[],
            )
            self.assertEqual(out_empty["evidence"], [])

    def test_run_rag_query_hybrid_rerank_and_no_silent_fallback_on_load_error(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_path = Path(tmp_dir) / "doc.pdf"
            _create_pdf(pdf_path, ["Tablo 2 yöntemleri ve Mars araştırmaları."])

            col = create_vector_store(persist_directory=tmp_dir, collection_name="rerank_rag")
            emb_model = _FakeEmbeddingModel()
            index_document(str(pdf_path), col, emb_model)

            mock_llm = MagicMock(
                return_value="Tablo 2 yöntemleri açıklanmıştır (Kaynak: doc.pdf, Sayfa: 1)."
            )

            # Default mode remains dense; hybrid mode remains intact.
            res_dense = run_rag_query(
                "Tablo 2 yöntemleri", col, emb_model, max_distance=0.40, answer_fn=mock_llm
            )
            self.assertEqual(res_dense["retrieval_mode"], "dense")

            res_hybrid = run_rag_query(
                "Tablo 2 yöntemleri",
                col,
                emb_model,
                max_distance=0.40,
                answer_fn=mock_llm,
                retrieval_mode="hybrid",
            )
            self.assertEqual(res_hybrid["retrieval_mode"], "hybrid")

            # hybrid-rerank works when reranker model is provided.
            res_rerank = run_rag_query(
                "Tablo 2 yöntemleri",
                col,
                emb_model,
                max_distance=0.40,
                answer_fn=mock_llm,
                retrieval_mode="hybrid-rerank",
                reranker_model=_FakeCrossEncoder("tablo 2"),
            )
            self.assertEqual(res_rerank["retrieval_mode"], "hybrid-rerank")
            self.assertTrue(res_rerank["answered"])
            self.assertIn("rerank_score", res_rerank["evidence"][0])

            # Irrelevant query is still rejected before LLM in hybrid-rerank mode.
            mock_llm.reset_mock()
            res_irrel = run_rag_query(
                "Kırmızı elma tatlısı tarifi nedir?",
                col,
                emb_model,
                max_distance=0.40,
                answer_fn=mock_llm,
                retrieval_mode="hybrid-rerank",
                reranker_model=_FakeCrossEncoder("tablo 2"),
            )
            self.assertFalse(res_irrel["answered"])
            self.assertEqual(res_irrel["answer"], INSUFFICIENT_EVIDENCE_MESSAGE)
            mock_llm.assert_not_called()

            # Model load error must NOT silently fall back to dense or hybrid.
            with patch(
                "app.reranker.load_reranker_model",
                side_effect=RerankerLoadError("Cross-Encoder unavailable"),
            ):
                with self.assertRaises(RerankerLoadError):
                    run_rag_query(
                        "Tablo 2 yöntemleri",
                        col,
                        emb_model,
                        max_distance=0.40,
                        answer_fn=mock_llm,
                        retrieval_mode="hybrid-rerank",
                    )

    def test_cli_parse_args_accepts_hybrid_rerank(self):
        with patch.object(sys, "argv", ["main.py"]):
            args = _parse_args()
            self.assertEqual(args.retrieval_mode, "dense")

        with patch.object(
            sys,
            "argv",
            ["main.py", "--retrieval-mode", "hybrid-rerank", "--rerank-candidates", "12"],
        ):
            args = _parse_args()
            self.assertEqual(args.retrieval_mode, "hybrid-rerank")
            self.assertEqual(args.rerank_candidates, 12)


if __name__ == "__main__":
    unittest.main()

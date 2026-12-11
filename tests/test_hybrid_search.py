import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pymupdf

from app.hybrid_search import (
    BM25Index,
    hybrid_search_chunks,
    normalize_turkish_text,
    reciprocal_rank_fusion,
    tokenize_turkish,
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


class _FixedMockEmbeddingModel:
    """Deterministic embedding model where doc A/B/unrelated occupy orthogonal axes."""

    def encode(self, texts, normalize_embeddings=True):
        vectors = []
        for text in texts:
            lowered = normalize_turkish_text(text)
            if "halüsinasyon" in lowered or "uzay" in lowered or "mars" in lowered:
                vec = _unit_vector([1.0, 0.0, 0.0])
            elif "bütçe" in lowered or "tarım" in lowered or "sulama" in lowered:
                vec = _unit_vector([0.0, 1.0, 0.0])
            else:
                vec = _unit_vector([0.0, 0.0, 1.0])
            vectors.append(vec)
        return np.stack(vectors)


class TestHybridSearch(unittest.TestCase):
    def test_turkish_normalization_and_tokenization(self):
        self.assertEqual(normalize_turkish_text("İSTANBUL IŞIK ÜYZ’de"), "istanbul ışık üyz'de")

        tokens = tokenize_turkish("Tablo 1'e göre KVKK’nın 6698 sayılı Kanun’daki yeri nedir?")
        self.assertIn("tablo", tokens)
        self.assertIn("1", tokens)
        self.assertIn("kvkk", tokens)
        self.assertIn("6698", tokens)
        self.assertIn("kanun", tokens)
        self.assertNotIn("göre", tokens)
        self.assertNotIn("nedir", tokens)
        for tok in tokens:
            self.assertNotIn("'", tok)
            self.assertNotIn("?", tok)

    def test_bm25_scoring_and_ranking(self):
        records = [
            {
                "id": "c1",
                "text": "Genel tanıtım bölümü ve temel kavramlar.",
                "metadata": {"doc_id": "d1", "page_number": 1, "source": "kvkk.pdf"},
            },
            {
                "id": "c2",
                "text": "Halüsinasyon ve kara kutu kavramlarının tanımı burada açıklanır.",
                "metadata": {"doc_id": "d1", "page_number": 5, "source": "kvkk.pdf"},
            },
            {
                "id": "c3",
                "text": "Halüsinasyon örneği tek başına anılır.",
                "metadata": {"doc_id": "d1", "page_number": 22, "source": "kvkk.pdf"},
            },
        ]
        index = BM25Index(records)
        results = index.search("halüsinasyon ve kara kutu tanımı", top_k=5)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["id"], "c2")
        self.assertGreater(results[0]["bm25_score"], results[1]["bm25_score"])
        self.assertEqual(results[0]["metadata"]["page_number"], 5)
        self.assertEqual(results[0]["metadata"]["source"], "kvkk.pdf")

    def test_rrf_score_calculation_and_duplicate_chunk_merging(self):
        dense = [
            {"id": "c1", "text": "Chunk 1", "metadata": {"page_number": 1, "source": "a.pdf"}, "distance": 0.15},
            {"id": "c2", "text": "Chunk 2", "metadata": {"page_number": 2, "source": "a.pdf"}, "distance": 0.25},
        ]
        bm25 = [
            {"id": "c2", "text": "Chunk 2", "metadata": {"page_number": 2, "source": "a.pdf"}, "bm25_score": 4.2},
            {"id": "c3", "text": "Chunk 3", "metadata": {"page_number": 3, "source": "a.pdf"}, "bm25_score": 3.1},
        ]
        fused = reciprocal_rank_fusion(dense, bm25, k=60, top_k=5)

        # c2 is rank 2 in Dense and rank 1 in BM25 -> combined RRF beats single-list rank 1.
        self.assertEqual([item["id"] for item in fused], ["c2", "c1", "c3"])
        expected_c2 = (1.0 / (60 + 2)) + (1.0 / (60 + 1))
        expected_c1 = 1.0 / (60 + 1)
        expected_c3 = 1.0 / (60 + 2)
        self.assertAlmostEqual(fused[0]["rrf_score"], expected_c2, places=8)
        self.assertAlmostEqual(fused[1]["rrf_score"], expected_c1, places=8)
        self.assertAlmostEqual(fused[2]["rrf_score"], expected_c3, places=8)
        self.assertEqual(fused[0]["dense_rank"], 2)
        self.assertEqual(fused[0]["bm25_rank"], 1)
        self.assertEqual(fused[0]["metadata"]["page_number"], 2)

    def test_empty_queries_and_empty_results_are_handled_safely(self):
        empty_index = BM25Index([])
        self.assertEqual(empty_index.search("halüsinasyon"), [])

        non_empty = BM25Index(
            [{"id": "c1", "text": "", "metadata": {"page_number": 1, "source": "a.pdf"}}]
        )
        self.assertEqual(non_empty.search(""), [])
        self.assertEqual(non_empty.search("   "), [])
        self.assertEqual(non_empty.search("alakasız terim"), [])
        self.assertEqual(reciprocal_rank_fusion([], [], k=60, top_k=5), [])

    def test_document_id_isolation_across_dense_and_bm25(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            col = create_vector_store(persist_directory=tmp_dir, collection_name="iso_test")

            doc_a_id = build_document_id("a.pdf", "hash_a")
            doc_b_id = build_document_id("b.pdf", "hash_b")

            add_chunks_to_store(
                [
                    {
                        "text": "Gizli veri sorumlusu yükümlülüğü sadece belge A içindedir.",
                        "page_number": 3,
                        "source": "a.pdf",
                    }
                ],
                np.stack([_unit_vector([1.0, 0.0, 0.0])]),
                col,
                source="a.pdf",
                doc_hash="hash_a",
                source_path="a.pdf",
            )
            add_chunks_to_store(
                [
                    {
                        "text": "Gizli veri sorumlusu yükümlülüğü belge B içinde de geçer.",
                        "page_number": 7,
                        "source": "b.pdf",
                    }
                ],
                np.stack([_unit_vector([0.95, 0.05, 0.0])]),
                col,
                source="b.pdf",
                doc_hash="hash_b",
                source_path="b.pdf",
            )

            only_a = hybrid_search_chunks(
                query="veri sorumlusu yükümlülüğü",
                query_embedding=_unit_vector([1.0, 0.0, 0.0]),
                collection=col,
                n_results=5,
                candidate_k=20,
                rrf_k=60,
                document_ids=[doc_a_id],
            )
            self.assertEqual(len(only_a["evidence"]), 1)
            self.assertEqual(only_a["evidence"][0]["metadata"]["source"], "a.pdf")
            self.assertEqual(only_a["evidence"][0]["metadata"]["doc_id"], doc_a_id)
            self.assertEqual(only_a["evidence"][0]["metadata"]["page_number"], 3)

            only_b = hybrid_search_chunks(
                query="veri sorumlusu yükümlülüğü",
                query_embedding=_unit_vector([1.0, 0.0, 0.0]),
                collection=col,
                n_results=5,
                candidate_k=20,
                rrf_k=60,
                document_ids=doc_b_id,
            )
            self.assertEqual(len(only_b["evidence"]), 1)
            self.assertEqual(only_b["evidence"][0]["metadata"]["source"], "b.pdf")

            empty_selection = hybrid_search_chunks(
                query="veri sorumlusu",
                query_embedding=_unit_vector([1.0, 0.0, 0.0]),
                collection=col,
                document_ids=[],
            )
            self.assertEqual(empty_selection["evidence"], [])

    def test_rag_pipeline_supports_dense_default_and_hybrid_mode(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_uzay = Path(tmp_dir) / "uzay.pdf"
            pdf_tarim = Path(tmp_dir) / "tarim.pdf"
            _create_pdf(pdf_uzay, ["Mars gezegeni ve halüsinasyon araştırması."])
            _create_pdf(pdf_tarim, ["Damla sulama ve tarım bütçe planı."])

            col = create_vector_store(persist_directory=tmp_dir, collection_name="mode_test")
            model = _FixedMockEmbeddingModel()

            index_document(str(pdf_uzay), col, model)
            index_document(str(pdf_tarim), col, model)

            mock_llm = MagicMock(
                return_value="Mars gezegeni incelenmiştir (Kaynak: uzay.pdf, Sayfa: 1)."
            )

            # Default mode must remain 'dense'.
            res_default = run_rag_query(
                "Mars halüsinasyon",
                col,
                model,
                max_distance=0.40,
                answer_fn=mock_llm,
            )
            self.assertEqual(res_default["retrieval_mode"], "dense")
            self.assertTrue(res_default["answered"])

            # Hybrid mode works cleanly and preserves source/page citations.
            res_hybrid = run_rag_query(
                "Mars halüsinasyon",
                col,
                model,
                max_distance=0.40,
                answer_fn=mock_llm,
                retrieval_mode="hybrid",
            )
            self.assertEqual(res_hybrid["retrieval_mode"], "hybrid")
            self.assertTrue(res_hybrid["answered"])
            self.assertEqual(res_hybrid["evidence"][0]["metadata"]["source"], "uzay.pdf")
            self.assertEqual(res_hybrid["evidence"][0]["metadata"]["page_number"], 1)

            # Irrelevant query in hybrid mode is still rejected before LLM.
            mock_llm.reset_mock()
            res_irrel = run_rag_query(
                "Kırmızı elma tatlısı tarifi nedir?",
                col,
                model,
                max_distance=0.40,
                answer_fn=mock_llm,
                retrieval_mode="hybrid",
            )
            self.assertFalse(res_irrel["answered"])
            self.assertEqual(res_irrel["answer"], INSUFFICIENT_EVIDENCE_MESSAGE)
            mock_llm.assert_not_called()

            with self.assertRaises(ValueError):
                run_rag_query(
                    "Mars",
                    col,
                    model,
                    retrieval_mode="invalid_mode",
                    answer_fn=mock_llm,
                )

    def test_cli_parse_args_retrieval_mode_default_and_hybrid(self):
        import sys
        from unittest.mock import patch

        with patch.object(sys, "argv", ["main.py"]):
            args = _parse_args()
            self.assertEqual(args.retrieval_mode, "dense")

        with patch.object(
            sys,
            "argv",
            ["main.py", "--retrieval-mode", "hybrid", "--doc-id", "abc123"],
        ):
            args = _parse_args()
            self.assertEqual(args.retrieval_mode, "hybrid")
            self.assertEqual(args.doc_ids, ["abc123"])


if __name__ == "__main__":
    unittest.main()

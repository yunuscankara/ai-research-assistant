import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pymupdf

from app.embedding import generate_embeddings, load_embedding_model
from app.llm import SYSTEM_PROMPT_TEMPLATE, generate_answer
from app.vector_store import create_vector_store
from main import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    build_context_blocks,
    extract_traceable_citations,
    index_document,
    run_rag_query,
)


def _create_pdf(path: Path, pages_text: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


class _FakeEmbeddingModel:
    """Fast deterministic embedding model for unit tests without LLM calls."""

    def __init__(self):
        self.encode_calls = 0

    def encode(self, texts, normalize_embeddings=True):
        self.encode_calls += 1
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "climate" in lowered or "temperature" in lowered:
                vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            elif "database" in lowered or "sql" in lowered:
                vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            else:
                vec = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            if normalize_embeddings:
                vec = vec / np.linalg.norm(vec)
            vectors.append(vec)
        return np.stack(vectors)


class TestRagPipeline(unittest.TestCase):
    def test_system_prompt_is_general_purpose_and_has_no_exam_hardcoding(self):
        lowered = SYSTEM_PROMPT_TEMPLATE.lower()
        self.assertNotIn("ziraat", lowered)
        self.assertNotIn("exam subjects", lowered)
        self.assertNotIn("degree programs", lowered)
        self.assertIn("retrieved context", lowered)
        self.assertIn("do not contain enough information", lowered)

    def test_context_blocks_include_source_and_page_number(self):
        evidence = [
            {
                "id": "doc1_chunk_0",
                "text": "Güneş enerjisi kurulu gücü artmaktadır.",
                "metadata": {"source": "enerji.pdf", "page_number": 4},
                "distance": 0.21,
            }
        ]
        context = build_context_blocks(evidence)
        self.assertIn("Kaynak: enerji.pdf", context)
        self.assertIn("Sayfa: 4", context)
        self.assertIn("Güneş enerjisi kurulu gücü artmaktadır.", context)

    def test_extract_traceable_citations_ignores_unused_and_fabricated_sources(self):
        evidence = [
            {
                "id": "c1",
                "text": "Bütçe 10 milyon TL'dir.",
                "metadata": {"source": "rapor.pdf", "page_number": 2},
                "distance": 0.20,
            },
            {
                "id": "c2",
                "text": "Ek bilgi.",
                "metadata": {"source": "rapor.pdf", "page_number": 5},
                "distance": 0.35,
            },
        ]
        answer = (
            "Bütçe 10 milyon TL olarak belirlenmiştir (Kaynak: rapor.pdf, Sayfa: 2). "
            "Uydurma referans (Kaynak: sahte.pdf, Sayfa: 99)."
        )
        cited = extract_traceable_citations(answer, evidence)
        self.assertEqual(cited, [("rapor.pdf", 2)])

    def test_index_document_skips_reembedding_when_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_path = Path(tmp_dir) / "climate.pdf"
            _create_pdf(pdf_path, ["İklim değişikliği ortalama sıcaklık artışına neden olur."])

            col = create_vector_store(persist_directory=tmp_dir, collection_name="rag_test")
            fake_model = _FakeEmbeddingModel()

            res1 = index_document(str(pdf_path), col, fake_model)
            self.assertEqual(res1["status"], "indexed")
            self.assertEqual(fake_model.encode_calls, 1)

            res2 = index_document(str(pdf_path), col, fake_model)
            self.assertEqual(res2["status"], "skipped")
            self.assertEqual(fake_model.encode_calls, 1)

    def test_irrelevant_question_rejected_before_llm_and_relevant_uses_context(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf1 = Path(tmp_dir) / "climate.pdf"
            pdf2 = Path(tmp_dir) / "database.pdf"
            _create_pdf(pdf1, ["Climate report: average global temperature rose by 1.5 degrees."])
            _create_pdf(pdf2, ["Database architecture uses SQL indexing for fast lookups."])

            col = create_vector_store(persist_directory=tmp_dir, collection_name="rag_test")
            fake_model = _FakeEmbeddingModel()

            index_document(str(pdf1), col, fake_model)
            index_document(str(pdf2), col, fake_model)

            mock_llm = MagicMock(
                return_value="Ortalama küresel sıcaklık artışı 1.5 derecedir (Kaynak: climate.pdf, Sayfa: 1)."
            )

            # Irrelevant query -> cosine distance ~1.0 > max_distance=0.40 -> LLM must NOT be called.
            irrelevant = run_rag_query(
                "Kırmızı elma tatlısı tarifi nedir?",
                col,
                fake_model,
                max_distance=0.40,
                answer_fn=mock_llm,
            )
            self.assertFalse(irrelevant["answered"])
            self.assertEqual(irrelevant["answer"], INSUFFICIENT_EVIDENCE_MESSAGE)
            self.assertEqual(irrelevant["evidence"], [])
            mock_llm.assert_not_called()

            # Relevant query -> retrieves climate.pdf page 1, formats context with source & page, calls LLM.
            relevant = run_rag_query(
                "What is the climate temperature increase?",
                col,
                fake_model,
                max_distance=0.40,
                answer_fn=mock_llm,
            )
            self.assertTrue(relevant["answered"])
            mock_llm.assert_called_once()
            passed_context = mock_llm.call_args.kwargs["context"]
            self.assertIn("Kaynak: climate.pdf", passed_context)
            self.assertIn("Sayfa: 1", passed_context)
            self.assertEqual(relevant["cited_sources"], [("climate.pdf", 1)])

    def test_real_embedding_model_retrieval_and_threshold_rejection(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf1 = Path(tmp_dir) / "uzay.pdf"
            pdf2 = Path(tmp_dir) / "tarim.pdf"
            _create_pdf(
                pdf1,
                ["Mars yüzeyi demir oksit nedeniyle kızıl renklidir ve atmosferi incedir."],
            )
            _create_pdf(
                pdf2,
                ["Damla sulama yöntemi tarımda su tasarrufu sağlar ve verimi artırır."],
            )

            model = load_embedding_model()
            col = create_vector_store(persist_directory=tmp_dir, collection_name="real_emb_test")

            index_document(str(pdf1), col, model)
            index_document(str(pdf2), col, model)
            self.assertEqual(col.count(), 2)

            mock_llm = MagicMock(
                return_value="Mars yüzeyi demir oksit nedeniyle kızıldır (Kaynak: uzay.pdf, Sayfa: 1)."
            )

            # Relevant query using real multilingual embeddings.
            res_rel = run_rag_query(
                "Mars yüzeyi neden kızıl renktedir?",
                col,
                model,
                n_results=2,
                max_distance=0.55,
                answer_fn=mock_llm,
            )
            self.assertTrue(res_rel["answered"])
            self.assertEqual(res_rel["evidence"][0]["metadata"]["source"], "uzay.pdf")
            self.assertEqual(res_rel["evidence"][0]["metadata"]["page_number"], 1)

            # Completely unrelated query with real embeddings should be rejected before LLM.
            mock_llm.reset_mock()
            res_irrel = run_rag_query(
                "Ortaçağ Avrupa müzik enstrümanları nelerdir?",
                col,
                model,
                n_results=2,
                max_distance=0.55,
                answer_fn=mock_llm,
            )
            self.assertFalse(res_irrel["answered"])
            mock_llm.assert_not_called()

    def test_llm_input_validation_and_mocked_error_handling(self):
        with self.assertRaises(ValueError):
            generate_answer("", "some context")
        with self.assertRaises(ValueError):
            generate_answer("some question", "   ")

        with patch("app.llm.requests.post") as mock_post:
            mock_resp = MagicMock()
            mock_resp.raise_for_status.return_value = None
            mock_resp.json.return_value = {"message": {"content": "Test yanıtı"}}
            mock_post.return_value = mock_resp

            out = generate_answer("Soru?", "[Kanıt 1 | Kaynak: a.pdf | Sayfa: 1]\nMetin.")
            self.assertEqual(out, "Test yanıtı")


if __name__ == "__main__":
    unittest.main()

import re
import tempfile
import unittest
from pathlib import Path

from app.config import DEFAULT_CONFIG
from app.embedding import load_embedding_model
from app.evaluation import is_abstention_answer
from app.llm import check_ollama_health
from app.vector_store import create_vector_store
from main import index_document, run_rag_query


class TestOllamaIntegration(unittest.TestCase):
    def test_real_ollama_qwen_end_to_end_when_available(self):
        health = check_ollama_health(
            ollama_url=DEFAULT_CONFIG.ollama_url,
            model_name=DEFAULT_CONFIG.ollama_model,
        )
        if not health["reachable"]:
            self.skipTest(
                f"Ollama service is unreachable at {DEFAULT_CONFIG.ollama_url}: {health['error']}"
            )
        if not health["model_available"]:
            self.skipTest(
                f"Model '{DEFAULT_CONFIG.ollama_model}' is not pulled in Ollama. "
                f"Available models: {health['available_models']}"
            )

        sample_pdf = Path("data/sample.pdf")
        if not sample_pdf.exists():
            self.skipTest("data/sample.pdf not found.")

        model = load_embedding_model()
        with tempfile.TemporaryDirectory() as tmp_dir:
            col = create_vector_store(
                persist_directory=tmp_dir, collection_name="ollama_live_test"
            )
            index_document(str(sample_pdf), col, model)

            res = run_rag_query(
                query="6698 sayılı Kanunun 3. maddesine göre kişisel veri nasıl tanımlanmaktadır?",
                collection=col,
                model=model,
                n_results=5,
                max_distance=DEFAULT_CONFIG.max_distance,
            )
            self.assertTrue(res["answered"])
            lowered_ans = res["answer"].lower()
            self.assertTrue(
                "gerçek kişi" in lowered_ans or "belirlenebilir" in lowered_ans,
                msg=f"Expected personal data definition in answer, got: {res['answer']!r}",
            )
            self.assertGreater(len(res["evidence"]), 0)

            # In-domain unanswerable KVKK trap: may be rejected pre-LLM OR abstained/refused by LLM without inventing TL amounts.
            unans_fine = run_rag_query(
                query="6698 sayılı Kanuna göre 2026 yılında idari para cezalarının alt ve üst tutarları kaç TL'dir?",
                collection=col,
                model=model,
                n_results=5,
                max_distance=DEFAULT_CONFIG.max_distance,
            )
            lowered_fine = unans_fine["answer"].lower()
            rejected_pre_llm = not unans_fine["answered"]
            abstained_by_llm = unans_fine["answered"] and (
                is_abstention_answer(unans_fine["answer"])
                or "bilgiye ihtiyaç" in lowered_fine
                or "yeterli bilgi" in lowered_fine
            )
            self.assertTrue(
                rejected_pre_llm or abstained_by_llm,
                msg=f"Model neither rejected nor abstained on fine query: {unans_fine['answer']!r}",
            )
            self.assertIsNone(
                re.search(r"\b\d[\d.]*\s*(?:tl|lira|₺)\b", unans_fine["answer"], re.IGNORECASE),
                msg=f"Model hallucinated a fine amount: {unans_fine['answer']!r}",
            )

            # Out-of-domain query must be rejected pre-LLM by similarity threshold.
            unans_ood = run_rag_query(
                query="Kırmızı elma tatlısı tarifi nedir?",
                collection=col,
                model=model,
                n_results=5,
                max_distance=DEFAULT_CONFIG.max_distance,
            )
            self.assertFalse(unans_ood["answered"])


if __name__ == "__main__":
    unittest.main()

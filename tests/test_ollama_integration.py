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
                query="Yazılı sınav toplam kaç sorudan oluşuyor ve kaç dakika sürüyor?",
                collection=col,
                model=model,
                n_results=5,
                max_distance=DEFAULT_CONFIG.max_distance,
            )
            self.assertTrue(res["answered"])
            self.assertIn("140", res["answer"])
            self.assertIn("160", res["answer"])
            self.assertGreater(len(res["evidence"]), 0)

            # In-domain unanswerable query: may be rejected pre-LLM by threshold OR refused by LLM.
            unans_salary = run_rag_query(
                query="Ziraat Bankası Uzman Yardımcılarının başlangıç maaşı nedir?",
                collection=col,
                model=model,
                n_results=5,
                max_distance=DEFAULT_CONFIG.max_distance,
            )
            rejected_pre_llm = not unans_salary["answered"]
            abstained_by_llm = unans_salary["answered"] and is_abstention_answer(
                unans_salary["answer"]
            )
            self.assertTrue(
                rejected_pre_llm or abstained_by_llm,
                msg=f"Model neither rejected nor abstained on salary query: {unans_salary['answer']!r}",
            )
            self.assertIsNone(
                re.search(r"\b\d[\d.]*\s*(?:tl|lira|₺)\b", unans_salary["answer"], re.IGNORECASE),
                msg=f"Model hallucinated a salary amount: {unans_salary['answer']!r}",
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

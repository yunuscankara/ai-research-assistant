import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pymupdf

from app.evaluation import (
    evaluate_pipeline,
    evaluate_retrieval_for_item,
    format_evaluation_report,
    is_abstention_answer,
    load_golden_dataset,
    save_evaluation_report,
    score_answer_support,
    score_citation_correctness,
)


def _create_pdf(path: Path, pages_text: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


class _FakeEvalEmbeddingModel:
    def encode(self, texts, normalize_embeddings=True):
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "solar" in lowered or "energy" in lowered:
                vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            elif "budget" in lowered or "cost" in lowered:
                vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            else:
                vec = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            if normalize_embeddings:
                vec = vec / np.linalg.norm(vec)
            vectors.append(vec)
        return np.stack(vectors)


class TestEvaluation(unittest.TestCase):
    def test_golden_dataset_is_valid_and_covers_required_categories(self):
        dataset = load_golden_dataset("eval/golden_dataset.json")
        items = dataset["items"]
        self.assertEqual(len(items), 20)
        self.assertIn("KVKK", dataset.get("document_title", ""))

        answerables = [item for item in items if item["answerable"]]
        unanswerables = [item for item in items if not item["answerable"]]
        categories = {item["category"] for item in items}

        self.assertEqual(len(answerables), 17)
        self.assertEqual(len(unanswerables), 3)
        self.assertTrue(
            {"direct", "multi_fact", "semantic", "table"}.issubset(categories)
        )

        for item in answerables:
            self.assertTrue(item["expected_pages"])
            self.assertTrue(item["relevant_evidence"])
            self.assertEqual(item["expected_source"], "sample.pdf")

        for item in unanswerables:
            self.assertEqual(item["expected_pages"], [])

    def test_retrieval_metrics_recall_and_mrr(self):
        item = {
            "id": "t1",
            "question": "What is the quota and city?",
            "answerable": True,
            "expected_source": "doc.pdf",
            "expected_pages": [1, 2],
            "relevant_evidence": ["quota is 150", "city is Istanbul"],
        }
        candidates = [
            {
                "id": "c0",
                "text": "Unrelated chunk.",
                "metadata": {"source": "doc.pdf", "page_number": 3},
                "distance": 0.10,
            },
            {
                "id": "c1",
                "text": "The quota is 150 for this year.",
                "metadata": {"source": "doc.pdf", "page_number": 1},
                "distance": 0.20,
            },
            {
                "id": "c2",
                "text": "Working city is Istanbul.",
                "metadata": {"source": "doc.pdf", "page_number": 2},
                "distance": 0.25,
            },
        ]

        res = evaluate_retrieval_for_item(item, candidates, top_k=3)
        self.assertEqual(res["hit_at_k"], 1.0)
        self.assertEqual(res["recall_at_k"], 1.0)
        self.assertAlmostEqual(res["reciprocal_rank"], 0.5)
        self.assertAlmostEqual(res["relevant_chunk_precision"], 2 / 3)

    def test_answer_support_detects_grounded_vs_hallucinated_numbers(self):
        context = (
            "[Kanıt 1 | Kaynak: doc.pdf | Sayfa: 1]\n"
            "Program süresi 3 yıl olup toplam 150 uzman istihdam edilecektir."
        )
        grounded = score_answer_support(
            "Toplam 150 uzman istihdam edilecek ve süre 3 yıl olacaktır (Kaynak: doc.pdf, Sayfa: 1).",
            context,
        )
        self.assertTrue(grounded["supported"])
        self.assertEqual(grounded["unsupported_numbers"], [])

        hallucinated = score_answer_support(
            "Toplam 500 uzman istihdam edilecek ve maaş 95000 TL olacaktır (Kaynak: doc.pdf, Sayfa: 1).",
            context,
        )
        self.assertFalse(hallucinated["supported"])
        self.assertIn("500", hallucinated["unsupported_numbers"])
        self.assertIn("95000", hallucinated["unsupported_numbers"])

    def test_citation_correctness_and_abstention_detection(self):
        evidence = [
            {
                "id": "c1",
                "text": "Solar capacity is 200 MW.",
                "metadata": {"source": "energy.pdf", "page_number": 2},
                "distance": 0.15,
            }
        ]
        item = {
            "id": "q_cite",
            "answerable": True,
            "expected_source": "energy.pdf",
            "expected_pages": [2],
        }
        good = score_citation_correctness(
            "Solar capacity is 200 MW (Kaynak: energy.pdf, Sayfa: 2).",
            evidence,
            item,
        )
        self.assertTrue(good["citation_correct"])
        self.assertFalse(good["has_fabricated_citation"])

        fabricated = score_citation_correctness(
            "Solar capacity is 200 MW (Kaynak: energy.pdf, Sayfa: 9).",
            evidence,
            item,
        )
        self.assertFalse(fabricated["citation_correct"])
        self.assertTrue(fabricated["has_fabricated_citation"])

        self.assertTrue(
            is_abstention_answer("Belgede bu soruya ilişkin bilgi yer almamaktadır.")
        )
        self.assertFalse(is_abstention_answer("Kapasite 200 MW olarak verilmiştir."))

    def test_is_abstention_answer_regression_on_real_model_outputs(self):
        # q02 real output: complete answer with a trailing disclaimer must NOT be treated as abstention.
        q02_real_output = (
            "Yazılı sınav 24 Ekim 2026 Cumartesi günü saat 14:00’te gerçekleştirilecektir. "
            "Bu sınav iki merkezde gerçekleşecektir: İstanbul-Anadolu ve İstanbul-Avrupa "
            "merkezlerinde (Kaynak: sample.pdf, Sayfa: 1).\n\n"
            "(Tablo ve diğer sorular için daha fazla bilgi, verilen kaynaklarla sınırlı olarak bulunmamaktadır.)"
        )
        self.assertFalse(is_abstention_answer(q02_real_output))

        # q08 real output: substantive bullet list with a trailing missing-part note is NOT full abstention.
        q08_real_output = (
            "Adayların yaş koşulu ve üniversite mezuniyet durumuyla ilgili kriterler, belirtildiği üzere:\n\n"
            "• Yurt içinde ve yurt dışında devamlı görev yapmasına engel olabilecek beden veya akıl hastalığı bulunmamak,\n"
            "• Yazılı sınava katılacak adaylar için ilgili lisans bölümlerinden mezun olmak.\n\n"
            "(Kaynak: sample.pdf, Sayfa: 2)\n\n"
            "Bu kriterlerin dışında, verilen metinde adayların yaş koşulu belirtilmemiş."
        )
        self.assertFalse(is_abstention_answer(q08_real_output))

        # q12 real output: pure refusal citing evidence header MUST be treated as abstention.
        q12_real_output = (
            "(Kanıt 1 | Kaynak: sample.pdf, Sayfa: 6) Kontenjan dağılımı tablosunda "
            "İletişim, Tasarım ve Medya ile Çevre ve Tarımsal Sistemler gruplarının kontenjan sayıları belirtilmemiştir."
        )
        self.assertTrue(is_abstention_answer(q12_real_output))

        # Salary real output: pure refusal with citation line MUST be treated as abstention.
        salary_real_output = (
            "Kaynak: sample.pdf, Sayfa: 1\n"
            "(Canlı metinde Ziraat Bankası Uzman Yardımcılarının başlangıç maaşı hakkında bilgi bulunmamaktadır.)"
        )
        self.assertTrue(is_abstention_answer(salary_real_output))

        # Past-tense Turkish abstention variant observed from qwen2.5:3b.
        salary_past_tense_output = (
            "Kaynak: sample.pdf, Sayfa: 1\n\n"
            "Answer: Kaynak bilgisi üzerinde yer almayan bir maaş belirlemesi bulunmamaktaydı."
        )
        self.assertTrue(is_abstention_answer(salary_past_tense_output))

        # Multi-clause Turkish refusal ("bulunamadı" + "verilmemiş") observed from qwen2.5:3b.
        salary_unprovided_output = (
            "Kaynak: sample.pdf, Sayfa: 1\n\n"
            "Answer: Kaynak bilgisi üzerinde bulunamadı. "
            "Ziraat Bankası Uzman Yardımcılarının başlangıç maaşı hakkında bilgi verilmemiş."
        )
        self.assertTrue(is_abstention_answer(salary_unprovided_output))

        # Colloquial refusal phrasing ("belirtildiği yok") observed from qwen2.5:3b.
        salary_yok_output = (
            "Kaynak: sample.pdf, Sayfa: 1\n\n"
            "Answer: Ziraat Bankası Uzman Yardımcılarının başlangıç maaşı hakkında verilen bilgilerde belirtildiği yok."
        )
        self.assertTrue(is_abstention_answer(salary_yok_output))

        # KVKK live Ollama refusal variants ("veri yoktur", "başvurulamamıştır", "belirtmedi").
        kvkk_refusal_output = (
            "Kaynak: sample.pdf, Sayfa: 43\n\n"
            "Girilen bilgilere göre, 6698 sayılı Kanuna ilişkin veri yoktur. "
            "Bu nedenle, 2026 yılında idari para cezalarının alt ve üst tutarlarını belirlemek için "
            "verilen kaynaklara başvurulamamıştır."
        )
        self.assertTrue(is_abstention_answer(kvkk_refusal_output))
        self.assertTrue(
            is_abstention_answer(
                "Kaynak: sample.pdf, Sayfa: 43\n\n"
                "Girilen metin, 6698 sayılı Kanunun 2026 yılında idari para cezalarının alt ve üst tutarlarını belirtmedi."
            )
        )
        self.assertTrue(
            is_abstention_answer(
                "Kaynak: sample.pdf, Sayfa: 43\n\n"
                "Girilen bilgilerde, 6698 sayılı Kanuna ilişkin bilgiler bulunmamaktadır. "
                "Bu nedenle, 2026 yılında idari para cezalarının alt ve üst tutarlarını belirlemek için "
                "verilen kaynaklara başvurulamamaktadır."
            )
        )
        self.assertTrue(is_abstention_answer("İstenen tutar kaynakta belirtilmedi."))
        self.assertTrue(is_abstention_answer("Bu ayrıntı kaynakta yer almıyor."))

        # Domain-specific negative or positive factual statements MUST NOT be classified as abstentions.
        self.assertFalse(
            is_abstention_answer(
                "6698 sayılı Kanunun 5. maddesinde sayılan işleme şartları arasında hiyerarşi bulunmamaktadır."
            )
        )
        self.assertFalse(
            is_abstention_answer(
                "Özel nitelikli kişisel verilerde meşru menfaat şartı mevcut değildir."
            )
        )
        self.assertFalse(is_abstention_answer("Mevcut değildir."))
        self.assertFalse(is_abstention_answer("Kanunda açıkça düzenlenmiştir."))

        # Two-sentence refusal explaining no info in source MUST be abstention.
        self.assertTrue(
            is_abstention_answer(
                "Verilen kaynaklarda 2026 yılı ceza tutarları yer almamaktadır. "
                "Rehberde bu konuda herhangi bir bilgi bulunmamaktadır."
            )
        )

        # Question restatement / information-need intro + explicit source insufficiency MUST be abstention.
        live_ollama_restatement_refusal = (
            "Kaynak: sample.pdf, Sayfa: 43'de verilen bilgilerle ilgili olarak 6698 sayılı Kanunun "
            "2026 yılında idari para cezalarının alt ve üst tutarlarını bulmak için gereken bilgi "
            "verilmesi gerekmektedir. Ancak, verilen kaynaklarda 2026 yılı için idari para ceza "
            "tutarları hakkında genel bir bilgi bulunmamaktadır."
        )
        self.assertTrue(is_abstention_answer(live_ollama_restatement_refusal))

        # Substantive partial factual answer + missing extra detail note MUST NOT be full abstention.
        partial_answer_with_missing_extra = (
            "Veri sorumlusu, kişisel verilerin işleme amaçlarını belirleyen gerçek veya tüzel kişidir "
            "(Kaynak: sample.pdf, Sayfa: 27). Ancak bu kişiye uygulanacak maaş tutarı kaynakta belirtilmedi."
        )
        self.assertFalse(is_abstention_answer(partial_answer_with_missing_extra))

    def test_evaluate_pipeline_end_to_end_with_mock_llm_and_json_save(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_path = Path(tmp_dir) / "energy.pdf"
            _create_pdf(
                pdf_path,
                [
                    "Solar energy output reached 200 MW in 2026.",
                    "Annual maintenance budget is 50000 USD.",
                ],
            )
            dataset = {
                "dataset_name": "synthetic_eval",
                "items": [
                    {
                        "id": "s1",
                        "category": "direct",
                        "question": "What is the solar energy output?",
                        "expected_answer": "200 MW in 2026",
                        "expected_source": "energy.pdf",
                        "expected_pages": [1],
                        "relevant_evidence": ["200 MW"],
                        "expected_answer_facts": ["200"],
                        "answerable": True,
                    },
                    {
                        "id": "s2",
                        "category": "unanswerable_missing",
                        "question": "What is the recipe for apple pie?",
                        "expected_answer": "Not in document.",
                        "expected_source": None,
                        "expected_pages": [],
                        "relevant_evidence": [],
                        "expected_answer_facts": [],
                        "answerable": False,
                    },
                ],
            }

            def mock_answer_fn(question: str, context: str) -> str:
                return "Solar energy output is 200 MW in 2026 (Kaynak: energy.pdf, Sayfa: 1)."

            report = evaluate_pipeline(
                dataset=dataset,
                pdf_paths=[str(pdf_path)],
                top_k=2,
                max_distance=0.40,
                include_generation=True,
                answer_fn=mock_answer_fn,
                evaluation_mode="full_mock",
                embedding_model=_FakeEvalEmbeddingModel(),
            )

            self.assertEqual(report["metadata"]["evaluation_mode"], "full_mock")
            self.assertEqual(report["retrieval_metrics"]["recall_at_k"], 1.0)
            self.assertEqual(report["retrieval_metrics"]["mrr"], 1.0)
            self.assertEqual(
                report["answer_quality_metrics"]["answerable_success_rate"], 1.0
            )
            self.assertEqual(
                report["answer_quality_metrics"]["citation_correctness_rate"], 1.0
            )
            self.assertEqual(
                report["answer_quality_metrics"]["unanswerable_rejection_rate"], 1.0
            )
            self.assertEqual(
                report["answer_quality_metrics"]["pre_llm_threshold_rejection_rate"],
                1.0,
            )

            text_report = format_evaluation_report(report)
            self.assertIn("RAG EVALUATION REPORT", text_report)
            self.assertIn("Recall@2", text_report)

            json_out = Path(tmp_dir) / "report.json"
            save_evaluation_report(report, json_out)
            loaded = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(loaded["metadata"]["dataset_name"], "synthetic_eval")


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
import requests
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config import DEFAULT_CONFIG, AppConfig
from app.hybrid_search import tokenize_turkish
from app.summarization import (
    EmptyDocumentError,
    InvalidPDFError,
    SourcePDFMissingError,
    SummarizationLLMUnavailableError,
    SummarizationOutputError,
    SummarizationTimeoutError,
    build_summary_chunks,
    call_ollama_chat,
    detect_document_language,
    extract_pdf_for_summarization,
    summarize_pages,
)
from app.llm import check_ollama_health
from app.vector_store import create_vector_store


def _create_pdf(path: Path, pages_text: list[str]) -> Path:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


def _create_pdf_with_table(path: Path) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 50), "Performance Benchmark Results")
    # Draw a simple 2x2 grid table with text inside cells
    x0, y0, x1, y1 = 72, 80, 372, 160
    mid_x, mid_y = 222, 120
    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(x0, y0, x1, y1))
    shape.draw_line((mid_x, y0), (mid_x, y1))
    shape.draw_line((x0, mid_y), (x1, mid_y))
    shape.finish(color=(0, 0, 0), width=1)
    shape.commit()
    page.insert_text((80, 105), "Model")
    page.insert_text((230, 105), "Accuracy")
    page.insert_text((80, 145), "Qwen-3B")
    page.insert_text((230, 145), "92.4%")
    doc.save(str(path))
    doc.close()
    return path


class _DeterministicEmbeddingModel:
    _VOCAB = ("gradient", "descent", "kisisel", "veri", "bayesian", "network")

    def encode(self, texts, convert_to_numpy=False, **kwargs):
        vectors = []
        for text in texts:
            tokens = set(tokenize_turkish(text, remove_stopwords=False))
            vec = [1.0 if term in tokens else 0.0 for term in self._VOCAB]
            if not any(vec):
                vec = [0.1] * len(self._VOCAB)
            vectors.append(vec)
        return vectors


class _DeterministicRerankerModel:
    def predict(self, pairs, batch_size=8, show_progress_bar=False):
        return [1.0 for _ in pairs]


class TestSummarizationExtraction(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_multipage_and_empty_pages_preserve_numbering(self):
        pdf_path = _create_pdf(
            self.root / "multi.pdf",
            [
                "Page one introduces Gradient Descent optimization.",
                "",
                "Page three explains Learning Rate schedules such as 0.001.",
            ],
        )
        result = extract_pdf_for_summarization(pdf_path)
        self.assertEqual(result["total_pages"], 3)
        self.assertEqual(result["valid_page_numbers"], [1, 3])
        self.assertEqual(result["empty_pages"], [2])
        self.assertEqual(result["pages"][0]["page_number"], 1)
        self.assertEqual(result["pages"][1]["page_number"], 3)

    def test_missing_pdf_raises_source_missing_error(self):
        with self.assertRaises(SourcePDFMissingError):
            extract_pdf_for_summarization(self.root / "does_not_exist.pdf")

    def test_invalid_pdf_raises_invalid_pdf_error(self):
        bad_pdf = self.root / "corrupt.pdf"
        bad_pdf.write_text("not a pdf", encoding="utf-8")
        with self.assertRaises(InvalidPDFError):
            extract_pdf_for_summarization(bad_pdf)

    def test_all_empty_pages_raises_empty_document_error(self):
        empty_pdf = _create_pdf(self.root / "blank.pdf", ["", ""])
        with self.assertRaises(EmptyDocumentError):
            extract_pdf_for_summarization(empty_pdf)

    def test_table_extraction_is_preserved(self):
        table_pdf = _create_pdf_with_table(self.root / "table.pdf")
        result = extract_pdf_for_summarization(table_pdf)
        self.assertEqual(len(result["pages"]), 1)
        page = result["pages"][0]
        self.assertIn("Performance Benchmark Results", page["text"])
        self.assertIn("92.4%", page["text"])


class TestSummarizationChunking(unittest.TestCase):
    def test_empty_pages_returns_empty_list(self):
        self.assertEqual(build_summary_chunks([]), [])

    def test_long_document_preserves_order_and_page_boundaries(self):
        pages = [
            {"page_number": i, "text": f"Section {i} discusses topic {i}. " * 40}
            for i in range(1, 8)
        ]
        chunks = build_summary_chunks(pages, max_chars=1500)
        self.assertGreater(len(chunks), 2)
        self.assertEqual(
            [c.section_index for c in chunks], list(range(1, len(chunks) + 1))
        )
        seen_pages = []
        for chunk in chunks:
            self.assertGreater(len(chunk.page_numbers), 0)
            for p in chunk.page_numbers:
                self.assertIn(f"[Page {p}]", chunk.text)
                seen_pages.append(p)
        self.assertEqual(sorted(set(seen_pages)), list(range(1, 8)))

    def test_oversized_single_page_respects_sentence_boundaries(self):
        long_page = " ".join(
            f"Sentence number {i} explains gradient descent convergence."
            for i in range(1, 60)
        )
        chunks = build_summary_chunks(
            [{"page_number": 4, "text": long_page}],
            max_chars=600,
        )
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertEqual(chunk.page_numbers, [4])
            self.assertTrue(chunk.text.startswith("[Page 4]\n"))
            self.assertTrue(chunk.text.rstrip().endswith("."))


class TestSummarizationPipeline(unittest.TestCase):
    def test_language_detection_preserves_turkish_and_english(self):
        tr_pages = [
            {
                "page_number": 1,
                "text": "6698 sayılı Kanun kapsamında kişisel verilerin işlenmesi ve korunması esastır.",
            }
        ]
        en_pages = [
            {
                "page_number": 1,
                "text": "Gradient descent is an iterative optimization algorithm for minimizing loss.",
            }
        ]
        self.assertEqual(detect_document_language(tr_pages), "Turkish")
        self.assertEqual(detect_document_language(en_pages), "English")

    def test_map_reduce_chunk_scoped_citation_and_fact_preservation(self):
        pages = [
            {"page_number": 1, "text": "Gradient Descent updates parameters with learning rate 0.01."},
            {"page_number": 2, "text": "Batch normalization stabilizes training across 64-sample mini-batches."},
            {"page_number": 3, "text": "Dropout with rate 0.5 prevents overfitting in neural networks."},
            {"page_number": 4, "text": "Adam optimizer combines momentum beta1=0.9 and RMSProp beta2=0.999."},
        ]

        call_log = []

        def fake_llm(messages: list[dict]) -> str:
            user_content = messages[1]["content"]
            call_log.append(user_content)
            # Verify prompt injection defense is present in system prompt
            self.assertIn("UNTRUSTED DATA", messages[0]["content"])

            if "UNTRUSTED DOCUMENT EXCERPT:" in user_content:
                if "[Page 1]" in user_content:
                    return json.dumps(
                        {
                            "section_title": "Gradient Descent",
                            "summary": "Gradient Descent updates parameters using learning rate 0.01.",
                            "key_points": ["Learning rate 0.01"],
                            "important_concepts": [
                                {
                                    "term": "Learning Rate",
                                    "definition": "Step size parameter equal to 0.01.",
                                    "source_pages": [1, 99],  # 99 is hallucinated!
                                }
                            ],
                            "numerical_facts": ["0.01"],
                            "source_pages": [1, 4],  # 4 is outside chunk 1!
                        }
                    )
                return json.dumps(
                    {
                        "section_title": "Regularization & Adam",
                        "summary": "Dropout 0.5 and Adam (beta1=0.9, beta2=0.999) improve training.",
                        "key_points": ["Dropout 0.5", "Adam beta1=0.9"],
                        "important_concepts": [
                            {
                                "term": "Dropout",
                                "definition": "Regularization with rate 0.5.",
                                "source_pages": [3],
                            }
                        ],
                        "numerical_facts": ["0.5", "0.9", "0.999"],
                        "source_pages": [3, 4],
                    }
                )

            return json.dumps(
                {
                    "overview": "Overview covering Gradient Descent (0.01), Dropout (0.5), and Adam.",
                    "main_topics": ["Optimization", "Regularization"],
                    "sections": [
                        {
                            "title": "Gradient Descent",
                            "content": "Uses learning rate 0.01 to minimize loss.",
                            "source_chunk_indices": [1],
                            "source_pages": [1, 4, 99],  # 4 belongs to chunk 2, 99 invalid
                        },
                        {
                            "title": "Unverified Hallucinated Section",
                            "content": "This section has no valid chunk provenance.",
                            "source_chunk_indices": [99],
                            "source_pages": [2],
                        },
                    ],
                    "important_concepts": [
                        {
                            "term": "Learning Rate",
                            "definition": "Step size parameter (0.01).",
                            "source_chunk_indices": [1],
                            "source_pages": [1],
                        }
                    ],
                    "key_findings": ["Learning rate 0.01 and Dropout 0.5 are critical."],
                    "conclusion": "Combining Adam (0.9/0.999) and Dropout (0.5) stabilizes training.",
                }
            )

        result = summarize_pages(
            pages,
            document_name="ml_notes.pdf",
            doc_id="doc123",
            max_chunk_chars=180,
            llm_fn=fake_llm,
        )

        self.assertEqual(result["language"], "English")
        summary = result["summary"]
        self.assertIn("0.01", summary["overview"])
        # Section 1 came from chunk 1 (pages [1, 2]); page 4 and 99 must be stripped!
        sec1 = summary["sections"][0]
        self.assertEqual(sec1["source_pages"], [1])
        # Section 2 had invalid chunk index 99 -> source_pages must be empty (omitted)
        sec2 = summary["sections"][1]
        self.assertEqual(sec2["source_pages"], [])
        self.assertEqual(summary["important_concepts"][0]["source_pages"], [1])

    def test_hierarchical_reduction_triggers_for_many_chunks(self):
        pages = [
            {"page_number": i, "text": f"Topic {i} has metric {i * 10}%."}
            for i in range(1, 8)
        ]
        intermediate_calls = 0

        def fake_llm(messages: list[dict]) -> str:
            nonlocal intermediate_calls
            user_content = messages[1]["content"]
            if "UNTRUSTED DOCUMENT EXCERPT:" in user_content:
                return json.dumps(
                    {
                        "section_title": "Map Sec",
                        "summary": "Summary with metric 10%.",
                        "key_points": ["10%"],
                        "important_concepts": [],
                        "numerical_facts": ["10%"],
                        "source_pages": [1],
                    }
                )
            if "lossless intermediate summary" in user_content:
                intermediate_calls += 1
                return json.dumps(
                    {
                        "section_title": "Batch Sec",
                        "summary": "Consolidated batch preserving 10%.",
                        "key_points": ["10%"],
                        "important_concepts": [],
                        "numerical_facts": ["10%"],
                        "chunk_indices": [1, 2, 3],
                        "source_pages": [1, 2, 3],
                    }
                )
            return json.dumps(
                {
                    "overview": "Final overview preserving 10%.",
                    "main_topics": ["Topic 1"],
                    "sections": [
                        {
                            "title": "Combined",
                            "content": "Content with 10%.",
                            "source_chunk_indices": [1, 2],
                            "source_pages": [1, 2],
                        }
                    ],
                    "important_concepts": [],
                    "key_findings": ["10%"],
                    "conclusion": "Done.",
                }
            )

        res = summarize_pages(
            pages,
            document_name="long.pdf",
            max_chunk_chars=60,
            reduce_batch_size=3,
            max_reduce_chars=200,
            llm_fn=fake_llm,
        )
        self.assertGreater(intermediate_calls, 0)
        self.assertIn("10%", res["summary"]["overview"])

    def test_malformed_json_and_fence_recovery(self):
        pages = [{"page_number": 1, "text": "Valid English text."}]

        # Fenced JSON should succeed
        def fenced_llm(_msgs):
            return '```json\n{"overview": "OK", "main_topics": [], "sections": [{"title": "T", "content": "C", "source_chunk_indices": [1], "source_pages": [1]}], "important_concepts": [], "key_findings": [], "conclusion": "End"}\n```'

        res = summarize_pages(pages, document_name="ok.pdf", llm_fn=fenced_llm)
        self.assertEqual(res["summary"]["overview"], "OK")

        # Unparseable output should raise SummarizationOutputError
        with self.assertRaises(SummarizationOutputError):
            summarize_pages(
                pages,
                document_name="bad.pdf",
                llm_fn=lambda _msgs: "Here is a non-JSON response without braces",
            )

    def test_ollama_unavailable_and_timeout_errors(self):
        with patch("app.summarization.summarizer.requests.post") as mock_post:
            mock_post.side_effect = requests.ConnectionError("Connection refused")
            with self.assertRaises(SummarizationLLMUnavailableError):
                call_ollama_chat([{"role": "user", "content": "hi"}])

        with patch("app.summarization.summarizer.requests.post") as mock_post:
            mock_post.side_effect = requests.Timeout("Read timed out")
            with self.assertRaises(SummarizationTimeoutError):
                call_ollama_chat([{"role": "user", "content": "hi"}])


class TestSummaryAPIEndpoint(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.db_dir = self.root / "chroma"
        self.upload_dir = self.root / "uploads"
        self.fixtures_dir = self.root / "fixtures"
        self.fixtures_dir.mkdir(parents=True, exist_ok=True)

        self.collection = create_vector_store(
            persist_directory=str(self.db_dir),
            collection_name="test_summary_api",
        )
        self.config = AppConfig(
            db_path=str(self.db_dir),
            collection_name="test_summary_api",
            upload_dir=str(self.upload_dir),
            max_pdf_size_mb=1.0,
            max_pdf_pages=20,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _build_client(self, summary_llm_fn=None) -> TestClient:
        app = create_app(
            config=self.config,
            collection=self.collection,
            embedding_model=_DeterministicEmbeddingModel(),
            reranker_model=_DeterministicRerankerModel(),
            load_models=False,
            summary_llm_fn=summary_llm_fn,
        )
        return TestClient(app)

    def test_summary_endpoint_success_and_error_states(self):
        def ok_llm(msgs: list[dict]) -> str:
            if "UNTRUSTED DOCUMENT EXCERPT:" in msgs[1]["content"]:
                return json.dumps(
                    {
                        "section_title": "Intro",
                        "summary": "Covers Gradient Descent.",
                        "key_points": ["Gradient Descent"],
                        "important_concepts": [
                            {"term": "Loss", "definition": "Error metric.", "source_pages": [1]}
                        ],
                        "numerical_facts": [],
                        "source_pages": [1],
                    }
                )
            return json.dumps(
                {
                    "overview": "Document overview.",
                    "main_topics": ["Optimization"],
                    "sections": [
                        {
                            "title": "Intro",
                            "content": "Covers Gradient Descent.",
                            "source_chunk_indices": [1],
                            "source_pages": [1],
                        }
                    ],
                    "important_concepts": [
                        {
                            "term": "Loss",
                            "definition": "Error metric.",
                            "source_chunk_indices": [1],
                            "source_pages": [1],
                        }
                    ],
                    "key_findings": ["Gradient Descent minimizes loss."],
                    "conclusion": "Useful optimization method.",
                }
            )

        with self._build_client(summary_llm_fn=ok_llm) as client:
            pdf_path = _create_pdf(
                self.fixtures_dir / "notes.pdf",
                ["Gradient Descent minimizes the loss function."],
            )
            with pdf_path.open("rb") as f:
                upload_resp = client.post(
                    "/api/documents/upload",
                    files={"file": ("notes.pdf", f, "application/pdf")},
                )
            self.assertEqual(upload_resp.status_code, 200)
            doc_id = upload_resp.json()["document_id"]

            # 1. Valid summary request
            resp = client.post(f"/api/documents/{doc_id}/summary")
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["document_id"], doc_id)
            self.assertEqual(body["document_name"], "notes.pdf")
            self.assertEqual(body["language"], "English")
            self.assertEqual(body["summary"]["sections"][0]["source_pages"], [1])

            # 2. Unknown document -> 404
            missing_doc_resp = client.post("/api/documents/nonexistent-id/summary")
            self.assertEqual(missing_doc_resp.status_code, 404)

            # 3. Missing original PDF on disk -> 404 without leaking path
            stored_pdf = self.upload_dir / "notes.pdf"
            stored_pdf.unlink()
            missing_file_resp = client.post(f"/api/documents/{doc_id}/summary")
            self.assertEqual(missing_file_resp.status_code, 404)
            self.assertNotIn(str(self.upload_dir), missing_file_resp.text)

    def test_summary_endpoint_maps_timeout_and_unavailable_to_504_and_503(self):
        def timeout_llm(_msgs):
            raise SummarizationTimeoutError("timed out")

        with self._build_client(summary_llm_fn=timeout_llm) as client:
            pdf_path = _create_pdf(self.fixtures_dir / "t.pdf", ["Some text."])
            with pdf_path.open("rb") as f:
                doc_id = client.post(
                    "/api/documents/upload",
                    files={"file": ("t.pdf", f, "application/pdf")},
                ).json()["document_id"]
            resp = client.post(f"/api/documents/{doc_id}/summary")
            self.assertEqual(resp.status_code, 504)

        def unavail_llm(_msgs):
            raise SummarizationLLMUnavailableError("down")

        with self._build_client(summary_llm_fn=unavail_llm) as client:
            resp = client.post(f"/api/documents/{doc_id}/summary")
            self.assertEqual(resp.status_code, 503)


class TestRealOllamaSummarizationIntegration(unittest.TestCase):
    def test_real_ollama_summarization_when_available(self):
        health = check_ollama_health(
            ollama_url=DEFAULT_CONFIG.ollama_url,
            model_name=DEFAULT_CONFIG.ollama_model,
        )
        if not health["reachable"] or not health["model_available"]:
            self.skipTest("Ollama or configured model is not available locally.")

        pages = [
            {
                "page_number": 1,
                "text": (
                    "Gradient Descent is an iterative optimization algorithm used to minimize "
                    "a loss function. The learning rate (for example, 0.01) controls the step size."
                ),
            },
            {
                "page_number": 2,
                "text": (
                    "Overfitting occurs when a model memorizes training data. "
                    "Dropout with a rate of 0.5 and L2 regularization help prevent overfitting."
                ),
            },
        ]

        result = summarize_pages(
            pages,
            document_name="ml_basics.pdf",
            doc_id="live-test-doc",
            max_chunk_chars=3000,
        )
        self.assertEqual(result["language"], "English")
        summary = result["summary"]
        self.assertTrue(summary["overview"])
        self.assertGreater(len(summary["sections"]), 0)
        for sec in summary["sections"]:
            for page_num in sec["source_pages"]:
                self.assertIn(page_num, {1, 2})

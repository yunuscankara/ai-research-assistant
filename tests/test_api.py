import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
import requests
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config import AppConfig
from app.hybrid_search import tokenize_turkish
from app.reranker import RerankerLoadError
from app.vector_store import create_vector_store
from main import INSUFFICIENT_EVIDENCE_MESSAGE


def _create_sample_pdf(path: Path, pages_text: list[str]) -> Path:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


class _DeterministicEmbeddingModel:
    """Lightweight keyword-based embedding model for fast isolated API tests."""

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
    """Deterministic Cross-Encoder double scoring overlapping query/chunk tokens higher."""

    def predict(self, pairs, batch_size=8, show_progress_bar=False):
        scores = []
        for query, chunk_text in pairs:
            q_tokens = set(tokenize_turkish(query, remove_stopwords=True))
            c_tokens = set(tokenize_turkish(chunk_text, remove_stopwords=True))
            overlap = len(q_tokens & c_tokens)
            scores.append(float(overlap))
        return scores


class TestFastAPIBackend(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.db_dir = self.root / "test_chroma"
        self.upload_dir = self.root / "uploads"
        self.fixtures_dir = self.root / "fixtures"
        self.fixtures_dir.mkdir(parents=True, exist_ok=True)

        self.collection = create_vector_store(
            persist_directory=str(self.db_dir),
            collection_name="test_api_docs",
        )
        self.embedding_model = _DeterministicEmbeddingModel()
        self.reranker_model = _DeterministicRerankerModel()

        self.config = AppConfig(
            db_path=str(self.db_dir),
            collection_name="test_api_docs",
            upload_dir=str(self.upload_dir),
            max_pdf_size_mb=1.0,
            max_pdf_pages=20,
            max_distance=1.5,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _build_client(self, *, answer_fn=None, reranker_model=None, use_default_reranker=True):
        def _default_answer(question: str, context: str) -> str:
            first_line = context.splitlines()[0] if context else ""
            if "Kaynak:" in first_line and "Sayfa:" in first_line:
                parts = [part.strip() for part in first_line.strip("[]").split("|")]
                source_part = parts[1] if len(parts) > 1 else "Kaynak: unknown.pdf"
                page_part = parts[2] if len(parts) > 2 else "Sayfa: 1"
                return f"Bulunan bilgiye gore yanit uretildi ({source_part}, {page_part})."
            return "Yeterli bilgi bulunmamaktadir."

        active_reranker = self.reranker_model if use_default_reranker else reranker_model
        app = create_app(
            config=self.config,
            collection=self.collection,
            embedding_model=self.embedding_model,
            reranker_model=active_reranker,
            load_models=False,
            answer_fn=answer_fn or _default_answer,
        )
        return TestClient(app)

    def test_lifespan_loads_models_once_across_requests(self) -> None:
        with (
            patch(
                "app.api.dependencies.load_embedding_model",
                return_value=self.embedding_model,
            ) as mock_emb_loader,
            patch(
                "app.api.dependencies.load_reranker_model",
                return_value=self.reranker_model,
            ) as mock_rerank_loader,
            patch(
                "app.api.routes.health.check_ollama_health",
                return_value={
                    "reachable": True,
                    "model_available": True,
                    "available_models": ["qwen2.5:3b"],
                    "error": None,
                },
            ),
        ):
            app = create_app(
                config=self.config,
                collection=self.collection,
                load_models=True,
                answer_fn=lambda question, context: "Yanit (Kaynak: ml.pdf, Sayfa: 1).",
            )
            with TestClient(app) as client:
                pdf_path = _create_sample_pdf(
                    self.fixtures_dir / "ml.pdf",
                    ["Gradient descent optimizes parameters cleanly."],
                )
                with pdf_path.open("rb") as handle:
                    res = client.post(
                        "/api/documents/upload",
                        files={"file": ("ml.pdf", handle, "application/pdf")},
                    )
                self.assertEqual(res.status_code, 200)

                chat1 = client.post("/api/chat", json={"message": "gradient descent?"})
                chat2 = client.post("/api/chat", json={"message": "gradient descent?"})
                self.assertEqual(chat1.status_code, 200)
                self.assertEqual(chat2.status_code, 200)

            self.assertEqual(mock_emb_loader.call_count, 1)
            self.assertEqual(mock_rerank_loader.call_count, 1)

    def test_health_endpoint_hides_paths_and_reports_degraded_when_ollama_down(self) -> None:
        with patch(
            "app.api.routes.health.check_ollama_health",
            return_value={
                "reachable": False,
                "model_available": False,
                "available_models": [],
                "error": "Connection refused",
            },
        ):
            with self._build_client() as client:
                resp = client.get("/api/health")
                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                self.assertEqual(data["status"], "degraded")
                self.assertTrue(data["api_available"])
                self.assertFalse(data["ollama_available"])
                self.assertTrue(data["vector_db_available"])
                self.assertTrue(data["embedding_loaded"])
                self.assertTrue(data["reranker_loaded"])
                raw_json = resp.text
                self.assertNotIn(str(self.root), raw_json)
                self.assertNotIn("db_path", raw_json)

    def test_upload_validation_duplicate_skip_and_temp_cleanup(self) -> None:
        pdf_a = _create_sample_pdf(
            self.fixtures_dir / "notes.pdf",
            ["Gradient descent is an optimization algorithm on page one."],
        )
        pdf_dup = _create_sample_pdf(
            self.fixtures_dir / "notes_copy.pdf",
            ["Gradient descent is an optimization algorithm on page one."],
        )
        # Ensure identical content bytes by copying exact bytes from pdf_a
        pdf_dup.write_bytes(pdf_a.read_bytes())

        empty_text_pdf = _create_sample_pdf(self.fixtures_dir / "blank.pdf", [""])
        bad_header_pdf = self.fixtures_dir / "corrupt.pdf"
        bad_header_pdf.write_bytes(b"not a real pdf header")

        with self._build_client() as client:
            # 1. Valid upload
            with pdf_a.open("rb") as handle:
                up1 = client.post(
                    "/api/documents/upload",
                    files={"file": ("notes.pdf", handle, "application/pdf")},
                )
            self.assertEqual(up1.status_code, 200)
            body1 = up1.json()
            self.assertEqual(body1["status"], "indexed")
            self.assertEqual(body1["document_name"], "notes.pdf")
            self.assertEqual(body1["page_count"], 1)
            self.assertGreaterEqual(body1["chunk_count"], 1)

            # 2. Re-uploading same filename & identical content -> skipped
            with pdf_a.open("rb") as handle:
                up_skip = client.post(
                    "/api/documents/upload",
                    files={"file": ("notes.pdf", handle, "application/pdf")},
                )
            self.assertEqual(up_skip.status_code, 200)
            self.assertEqual(up_skip.json()["status"], "skipped")
            self.assertEqual(up_skip.json()["document_id"], body1["document_id"])

            # 3. Duplicate content under different filename -> duplicate
            with pdf_dup.open("rb") as handle:
                up_dup = client.post(
                    "/api/documents/upload",
                    files={"file": ("notes_copy.pdf", handle, "application/pdf")},
                )
            self.assertEqual(up_dup.status_code, 200)
            self.assertEqual(up_dup.json()["status"], "duplicate")
            self.assertEqual(up_dup.json()["duplicate_of"], "notes.pdf")
            self.assertFalse((self.upload_dir / "notes_copy.pdf").exists())

            # 4. Path traversal & non-PDF & corrupt & blank PDFs rejected cleanly
            trav = client.post(
                "/api/documents/upload",
                files={"file": ("../../evil.pdf", b"%PDF-1.4\n", "application/pdf")},
            )
            self.assertEqual(trav.status_code, 400)

            non_pdf = client.post(
                "/api/documents/upload",
                files={"file": ("notes.txt", b"hello", "text/plain")},
            )
            self.assertEqual(non_pdf.status_code, 400)

            with bad_header_pdf.open("rb") as handle:
                corrupt = client.post(
                    "/api/documents/upload",
                    files={"file": ("corrupt.pdf", handle, "application/pdf")},
                )
            self.assertEqual(corrupt.status_code, 400)

            with empty_text_pdf.open("rb") as handle:
                empty_res = client.post(
                    "/api/documents/upload",
                    files={"file": ("blank.pdf", handle, "application/pdf")},
                )
            self.assertEqual(empty_res.status_code, 422)
            self.assertFalse((self.upload_dir / "blank.pdf").exists())

            oversized = client.post(
                "/api/documents/upload",
                files={
                    "file": (
                        "huge.pdf",
                        b"%PDF-1.4\n" + (b"0" * (1024 * 1024 + 100)),
                        "application/pdf",
                    )
                },
            )
            self.assertEqual(oversized.status_code, 413)

            # Verify no .upload_* temporary files remain
            leftovers = list(self.upload_dir.glob(".upload_*"))
            self.assertEqual(leftovers, [])

    def test_document_listing_details_and_safe_deletion(self) -> None:
        pdf_a = _create_sample_pdf(
            self.fixtures_dir / "doc_a.pdf",
            ["Gradient descent converges smoothly."],
        )
        pdf_b = _create_sample_pdf(
            self.fixtures_dir / "doc_b.pdf",
            ["Bayesian network inference computes posteriors."],
        )

        with self._build_client() as client:
            with pdf_a.open("rb") as h1:
                doc_a_id = client.post(
                    "/api/documents/upload",
                    files={"file": ("doc_a.pdf", h1, "application/pdf")},
                ).json()["document_id"]
            with pdf_b.open("rb") as h2:
                doc_b_id = client.post(
                    "/api/documents/upload",
                    files={"file": ("doc_b.pdf", h2, "application/pdf")},
                ).json()["document_id"]

            list_resp = client.get("/api/documents")
            self.assertEqual(list_resp.status_code, 200)
            self.assertEqual(list_resp.json()["total"], 2)

            detail_resp = client.get(f"/api/documents/{doc_a_id}")
            self.assertEqual(detail_resp.status_code, 200)
            detail = detail_resp.json()
            self.assertEqual(detail["document_name"], "doc_a.pdf")
            self.assertTrue(detail["source_available"])
            self.assertNotIn("source_path", detail)

            del_resp = client.delete(f"/api/documents/{doc_a_id}")
            self.assertEqual(del_resp.status_code, 200)
            self.assertTrue(del_resp.json()["deleted"])
            self.assertGreaterEqual(del_resp.json()["chunks_deleted"], 1)
            # Original PDF file in upload_dir is preserved on disk
            self.assertTrue((self.upload_dir / "doc_a.pdf").exists())

            # Deleting non-existent or already-deleted doc returns 404
            del_again = client.delete(f"/api/documents/{doc_a_id}")
            self.assertEqual(del_again.status_code, 404)

            # Second document remains intact
            remaining = client.get("/api/documents").json()
            self.assertEqual(remaining["total"], 1)
            self.assertEqual(remaining["documents"][0]["document_id"], doc_b_id)

    def test_chat_scoping_verified_sources_and_abstention(self) -> None:
        pdf_a = _create_sample_pdf(
            self.fixtures_dir / "ml_notes.pdf",
            ["Gradient descent minimizes the loss function."],
        )
        pdf_b = _create_sample_pdf(
            self.fixtures_dir / "prob_notes.pdf",
            ["Bayesian network represents conditional dependencies."],
        )

        with self._build_client() as client:
            # Empty DB returns insufficient evidence with empty sources
            empty_chat = client.post("/api/chat", json={"message": "What is gradient descent?"})
            self.assertEqual(empty_chat.status_code, 200)
            self.assertFalse(empty_chat.json()["answered"])
            self.assertEqual(empty_chat.json()["answer"], INSUFFICIENT_EVIDENCE_MESSAGE)
            self.assertEqual(empty_chat.json()["sources"], [])

            with pdf_a.open("rb") as h1:
                doc_a_id = client.post(
                    "/api/documents/upload",
                    files={"file": ("ml_notes.pdf", h1, "application/pdf")},
                ).json()["document_id"]
            with pdf_b.open("rb") as h2:
                doc_b_id = client.post(
                    "/api/documents/upload",
                    files={"file": ("prob_notes.pdf", h2, "application/pdf")},
                ).json()["document_id"]

            # Scoped chat to doc_a succeeds with verified source strictly inside doc_a
            chat_a = client.post(
                "/api/chat",
                json={"message": "Explain gradient descent", "doc_id": doc_a_id},
            )
            self.assertEqual(chat_a.status_code, 200)
            data_a = chat_a.json()
            self.assertTrue(data_a["answered"])
            self.assertEqual(len(data_a["sources"]), 1)
            self.assertEqual(data_a["sources"][0]["document_id"], doc_a_id)
            self.assertEqual(data_a["sources"][0]["document_name"], "ml_notes.pdf")
            self.assertEqual(data_a["sources"][0]["page_number"], 1)
            self.assertTrue(data_a["sources"][0]["chunk_id"].startswith(f"{doc_a_id}_chunk_"))

            # Cross-document query without doc_id finds doc_b too
            chat_all = client.post(
                "/api/chat",
                json={"message": "What is bayesian network?"},
            )
            self.assertEqual(chat_all.status_code, 200)
            self.assertTrue(chat_all.json()["answered"])
            self.assertEqual(chat_all.json()["sources"][0]["document_id"], doc_b_id)

            # Querying doc_b topic while scoped strictly to doc_a keeps isolation (no doc_b leak)
            chat_isolated = client.post(
                "/api/chat",
                json={"message": "What is bayesian network?", "doc_id": doc_a_id},
            )
            self.assertEqual(chat_isolated.status_code, 200)
            for src in chat_isolated.json()["sources"]:
                self.assertEqual(src["document_id"], doc_a_id)

            # Missing doc_id -> 404
            missing_doc = client.post(
                "/api/chat",
                json={"message": "hello", "doc_id": "nonexistent_id"},
            )
            self.assertEqual(missing_doc.status_code, 404)

            # Blank question -> 422
            blank_q = client.post("/api/chat", json={"message": "   "})
            self.assertEqual(blank_q.status_code, 422)

    def test_chat_abstention_clears_sources_and_handles_missing_reranker_or_ollama(self) -> None:
        pdf_a = _create_sample_pdf(
            self.fixtures_dir / "kvkk_demo.pdf",
            ["Kisisel veri kimligi belirli gercek kisiye iliskin her turlu bilgidir."],
        )

        # Case 1: LLM abstains -> sources must be empty
        with self._build_client(
            answer_fn=lambda question, context: (
                "Verilen kaynaklarda bu konuda yeterli bilgi bulunmamaktadır (Kaynak: kvkk_demo.pdf, Sayfa: 1)."
            )
        ) as client:
            with pdf_a.open("rb") as h:
                client.post(
                    "/api/documents/upload",
                    files={"file": ("kvkk_demo.pdf", h, "application/pdf")},
                )
            resp = client.post("/api/chat", json={"message": "kisisel veri nedir?"})
            self.assertEqual(resp.status_code, 200)
            self.assertFalse(resp.json()["answered"])
            self.assertEqual(resp.json()["sources"], [])

        # Case 2: Reranker startup failure -> 503 on chat without silent fallback
        with patch(
            "app.api.dependencies.load_embedding_model",
            return_value=self.embedding_model,
        ), patch(
            "app.api.dependencies.load_reranker_model",
            side_effect=RerankerLoadError("cache missing"),
        ):
            app = create_app(
                config=self.config,
                collection=self.collection,
                load_models=True,
            )
            with TestClient(app) as client:
                err_resp = client.post("/api/chat", json={"message": "kisisel veri nedir?"})
                self.assertEqual(err_resp.status_code, 503)

        # Case 3: Ollama unreachable -> 503
        def _failing_ollama(question: str, context: str) -> str:
            raise requests.ConnectionError("Ollama down")

        with self._build_client(answer_fn=_failing_ollama) as client:
            err_resp = client.post("/api/chat", json={"message": "kisisel veri nedir?"})
            self.assertEqual(err_resp.status_code, 503)


if __name__ == "__main__":
    unittest.main()

import io
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pymupdf

from app.ingestion import ingest_pdf, ingest_pdfs
from app.pdf_reader import validate_pdf_file
from app.vector_store import create_vector_store, list_indexed_documents
from main import _parse_args, main as cli_main, run_rag_query


def _unit_vector(values: list[float]) -> np.ndarray:
    arr = np.array(values, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def _create_pdf(
    path: Path,
    pages_text: list[str],
    encrypt_password: str | None = None,
) -> None:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    if encrypt_password:
        doc.save(
            str(path),
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw=encrypt_password,
            user_pw=encrypt_password,
        )
    else:
        doc.save(str(path))
    doc.close()


class _FakeEmbeddingModel:
    """Fast deterministic embedding model with encode-call counter."""

    def __init__(self):
        self.encode_calls = 0

    def encode(self, texts, normalize_embeddings=True):
        self.encode_calls += 1
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "kuantum" in lowered or "fizik" in lowered:
                vec = _unit_vector([1.0, 0.0, 0.0])
            elif "biyoloji" in lowered or "hücre" in lowered:
                vec = _unit_vector([0.0, 1.0, 0.0])
            else:
                vec = _unit_vector([0.0, 0.0, 1.0])
            vectors.append(vec)
        return np.stack(vectors)


class _FakeReranker:
    def predict(self, pairs, batch_size: int = 8, show_progress_bar: bool = False):
        return np.array([1.0 / (idx + 1) for idx, _ in enumerate(pairs)], dtype=np.float32)


class TestDynamicIngestion(unittest.TestCase):
    def test_single_and_multi_pdf_ingestion_metadata_chunk_ids_and_restart_persistence(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_dir = Path(tmp_dir) / "chroma"
            pdf_physics = Path(tmp_dir) / "fizik_notlari.pdf"
            pdf_bio = Path(tmp_dir) / "biyoloji_kitabi.pdf"

            _create_pdf(
                pdf_physics,
                [
                    "Kuantum mekaniği atom altı parçacıkların davranışını inceler.",
                    "Fizik dersinde dalga fonksiyonu olasılık dağılımını verir.",
                ],
            )
            _create_pdf(
                pdf_bio,
                [
                    "Biyoloji bilimi canlı hücrelerin yapısını ve genetik aktarımı inceler.",
                ],
            )

            col = create_vector_store(persist_directory=str(db_dir))
            emb = _FakeEmbeddingModel()

            batch = ingest_pdfs([str(pdf_physics), str(pdf_bio)], col, emb)
            self.assertFalse(batch["has_failures"])
            self.assertEqual(batch["counts"]["indexed"], 2)

            res_phys, res_bio = batch["results"]
            self.assertEqual(res_phys["status"], "indexed")
            self.assertEqual(res_phys["document_name"], "fizik_notlari.pdf")
            self.assertEqual(res_phys["pages_count"], 2)
            self.assertEqual(res_phys["chunks_indexed"], 2)
            self.assertEqual(res_bio["status"], "indexed")
            self.assertEqual(res_bio["document_name"], "biyoloji_kitabi.pdf")
            self.assertEqual(res_bio["chunks_indexed"], 1)

            # Verify metadata & document-specific chunk IDs persisted across restart.
            reopened = create_vector_store(persist_directory=str(db_dir))
            self.assertEqual(reopened.count(), 3)
            stored = reopened.get(include=["metadatas"])
            for cid, meta in zip(stored["ids"], stored["metadatas"]):
                self.assertTrue(cid.startswith(f"{meta['doc_id']}_chunk_"))
                self.assertIn("document_name", meta)
                self.assertIn("file_hash", meta)
                self.assertIn("page_number", meta)
                self.assertIn("chunk_index", meta)

            listed = list_indexed_documents(reopened)
            self.assertEqual(len(listed), 2)
            self.assertEqual(
                {d["document_name"] for d in listed},
                {"fizik_notlari.pdf", "biyoloji_kitabi.pdf"},
            )

    def test_duplicate_unchanged_and_modified_pdf_handling(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            col = create_vector_store(persist_directory=tmp_dir)
            emb = _FakeEmbeddingModel()

            pdf_orig = Path(tmp_dir) / "lecture_notes.pdf"
            pdf_copy = Path(tmp_dir) / "lecture_notes_copy.pdf"
            pdf_other = Path(tmp_dir) / "unrelated.pdf"

            _create_pdf(pdf_orig, ["Kuantum dolanıklık deneyleri ilk versiyon."])
            shutil.copyfile(pdf_orig, pdf_copy)
            _create_pdf(pdf_other, ["Biyoloji ve hücre bölünmesi."])

            first = ingest_pdf(str(pdf_orig), col, emb)
            ingest_pdf(str(pdf_other), col, emb)
            calls_after_initial = emb.encode_calls
            self.assertEqual(first["status"], "indexed")
            self.assertEqual(col.count(), 2)

            # Re-ingesting identical unchanged file skips without re-embedding.
            skipped = ingest_pdf(str(pdf_orig), col, emb)
            self.assertEqual(skipped["status"], "skipped")
            self.assertEqual(skipped["doc_id"], first["doc_id"])
            self.assertEqual(emb.encode_calls, calls_after_initial)
            self.assertEqual(col.count(), 2)

            # Duplicate content at a different filename/path is detected without duplicate chunks.
            duplicate = ingest_pdf(str(pdf_copy), col, emb)
            self.assertEqual(duplicate["status"], "duplicate")
            self.assertEqual(duplicate["duplicate_of"], "lecture_notes.pdf")
            self.assertEqual(duplicate["chunks_indexed"], 0)
            self.assertEqual(emb.encode_calls, calls_after_initial)
            self.assertEqual(col.count(), 2)

            # Modifying lecture_notes.pdf updates only its own chunks and preserves unrelated.pdf.
            _create_pdf(
                pdf_orig,
                [
                    "Kuantum alan teorisi güncellenmiş sayfa 1.",
                    "Kuantum hesaplama güncellenmiş sayfa 2.",
                ],
            )
            updated = ingest_pdf(str(pdf_orig), col, emb)
            self.assertEqual(updated["status"], "updated")
            self.assertNotEqual(updated["doc_id"], first["doc_id"])
            self.assertEqual(updated["chunks_indexed"], 2)
            self.assertEqual(col.count(), 3)

            docs = {d["document_name"]: d for d in list_indexed_documents(col)}
            self.assertEqual(docs["unrelated.pdf"]["chunk_count"], 1)
            self.assertEqual(docs["lecture_notes.pdf"]["chunk_count"], 2)

    def test_document_isolation_across_all_retrieval_modes_and_multi_doc_citations(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            col = create_vector_store(persist_directory=tmp_dir)
            emb = _FakeEmbeddingModel()
            reranker = _FakeReranker()

            pdf_a = Path(tmp_dir) / "docA.pdf"
            pdf_b = Path(tmp_dir) / "docB.pdf"
            _create_pdf(pdf_a, ["Kuantum enerji seviyeleri kesiklidir."])
            _create_pdf(pdf_b, ["Biyoloji enerji üretimi mitokondride gerçekleşir."])

            res_a = ingest_pdf(str(pdf_a), col, emb)
            res_b = ingest_pdf(str(pdf_b), col, emb)
            doc_a_id = res_a["doc_id"]
            doc_b_id = res_b["doc_id"]

            # Querying all documents returns evidence from both with distinct citations.
            mock_llm_all = MagicMock(
                return_value=(
                    "Kuantum seviyeleri kesiklidir (Kaynak: docA.pdf, Sayfa: 1). "
                    "Biyoloji enerjisi mitokondride üretilir (Kaynak: docB.pdf, Sayfa: 1)."
                )
            )
            all_docs_res = run_rag_query(
                "enerji",
                col,
                emb,
                n_results=5,
                max_distance=1.5,
                answer_fn=mock_llm_all,
                retrieval_mode="hybrid",
            )
            self.assertEqual(
                all_docs_res["cited_sources"],
                [("docA.pdf", 1), ("docB.pdf", 1)],
            )

            # Querying filtered by doc_a_id across dense, hybrid, hybrid-rerank isolates docA only.
            mock_llm_single = MagicMock(
                return_value="Kuantum enerjisi (Kaynak: docA.pdf, Sayfa: 1)."
            )
            for mode in ("dense", "hybrid", "hybrid-rerank"):
                filtered = run_rag_query(
                    "enerji",
                    col,
                    emb,
                    n_results=5,
                    max_distance=1.5,
                    answer_fn=mock_llm_single,
                    retrieval_mode=mode,
                    reranker_model=reranker if mode == "hybrid-rerank" else None,
                    document_ids=[doc_a_id],
                )
                self.assertGreater(len(filtered["evidence"]), 0, msg=f"mode={mode}")
                for ev in filtered["evidence"]:
                    self.assertEqual(ev["metadata"]["doc_id"], doc_a_id)
                    self.assertEqual(ev["metadata"]["document_name"], "docA.pdf")
                    self.assertNotEqual(ev["metadata"]["doc_id"], doc_b_id)

    def test_pdf_validation_limits_corrupted_encrypted_empty_and_partial_failures(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            col = create_vector_store(persist_directory=str(tmp / "db"))
            emb = _FakeEmbeddingModel()

            # Missing file
            with self.assertRaises(FileNotFoundError):
                validate_pdf_file(str(tmp / "missing.pdf"))

            # Invalid path (directory instead of file) and empty string
            with self.assertRaises(ValueError):
                validate_pdf_file("")
            with self.assertRaises(ValueError):
                validate_pdf_file(str(tmp))

            # Non-PDF extension
            txt_file = tmp / "notes.txt"
            txt_file.write_text("Not a PDF", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx_ext:
                validate_pdf_file(str(txt_file))
            self.assertIn(".pdf", str(ctx_ext.exception))

            # 0-byte empty file
            zero_pdf = tmp / "zero.pdf"
            zero_pdf.write_bytes(b"")
            with self.assertRaises(ValueError):
                validate_pdf_file(str(zero_pdf))

            # Corrupted PDF (bad magic header)
            bad_pdf = tmp / "bad.pdf"
            bad_pdf.write_text("<html>not pdf</html>", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_pdf_file(str(bad_pdf))

            # Encrypted PDF
            enc_pdf = tmp / "encrypted.pdf"
            _create_pdf(enc_pdf, ["Secret notes."], encrypt_password="pw123")
            with self.assertRaises(ValueError) as ctx_enc:
                ingest_pdf(str(enc_pdf), col, emb)
            self.assertIn("encrypted", str(ctx_enc.exception).lower())

            # Blank pages only (no extractable text)
            blank_pdf = tmp / "blank.pdf"
            _create_pdf(blank_pdf, ["", ""])
            with self.assertRaises(ValueError):
                ingest_pdf(str(blank_pdf), col, emb)

            # Configurable size and page limits
            valid_multi = tmp / "valid_multi.pdf"
            _create_pdf(valid_multi, ["Page 1 fizik text.", "", "Page 3 kuantum text."])
            with self.assertRaises(ValueError):
                validate_pdf_file(str(valid_multi), max_file_size_mb=0.0001)
            with self.assertRaises(ValueError):
                ingest_pdf(str(valid_multi), col, emb, max_pages=2)

            # Partial extraction: blank page + readable pages succeeds with clear warning
            partial = ingest_pdf(str(valid_multi), col, emb)
            self.assertEqual(partial["status"], "indexed")
            self.assertEqual(partial["empty_pages"], [2])
            self.assertTrue(any("empty pages" in w.lower() for w in partial["warnings"]))

            # Simulated page-level parse failure keeps readable pages and reports warning
            partial_fail_pdf = tmp / "partial_fail.pdf"
            _create_pdf(partial_fail_pdf, ["Fizik okunabilir sayfa.", "Bozuk sayfa."])
            original_extract_page = __import__(
                "app.pdf_reader", fromlist=["_extract_page_with_pymupdf"]
            )._extract_page_with_pymupdf

            def fake_page_extract(page):
                if page.number == 1:
                    raise RuntimeError("corrupt page stream")
                return original_extract_page(page)

            with patch("app.pdf_reader._extract_page_with_pymupdf", side_effect=fake_page_extract):
                partial_err = ingest_pdf(str(partial_fail_pdf), col, emb)
            self.assertEqual(partial_err["status"], "indexed")
            self.assertEqual(len(partial_err["failed_pages"]), 1)
            self.assertEqual(partial_err["failed_pages"][0]["page_number"], 2)
            self.assertTrue(any("failed to parse" in w.lower() for w in partial_err["warnings"]))

    def test_cli_ingest_continues_on_failure_and_queries_by_doc_id(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            db_dir = tmp / "cli_db"
            good_pdf = tmp / "good.pdf"
            bad_pdf = tmp / "corrupt.pdf"
            _create_pdf(good_pdf, ["Kuantum hesaplama kübit kullanır."])
            bad_pdf.write_bytes(b"broken binary")

            fake_emb = _FakeEmbeddingModel()
            with patch("main.load_embedding_model", return_value=fake_emb):
                # Batch ingest with one valid and one bad PDF -> continues valid, returns exit code 1.
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = cli_main(
                        [
                            "--db-path",
                            str(db_dir),
                            "--ingest",
                            str(bad_pdf),
                            str(good_pdf),
                        ]
                    )
                output = buf.getvalue()
                self.assertEqual(code, 1)
                self.assertIn("[FAILED] corrupt.pdf", output)
                self.assertIn("[INDEXED] good.pdf", output)

                # Pure valid re-ingest succeeds with exit code 0 (skipped unchanged).
                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    code2 = cli_main(
                        ["--db-path", str(db_dir), "--ingest", str(good_pdf)]
                    )
                self.assertEqual(code2, 0)
                self.assertIn("[SKIPPED] good.pdf", buf2.getvalue())

                # List docs and verify querying with unknown doc_id fails cleanly.
                col = create_vector_store(persist_directory=str(db_dir))
                docs = list_indexed_documents(col)
                self.assertEqual(len(docs), 1)
                doc_id = docs[0]["doc_id"]

                buf_bad_id = io.StringIO()
                with redirect_stdout(buf_bad_id):
                    code_bad_id = cli_main(
                        [
                            "--db-path",
                            str(db_dir),
                            "--doc-id",
                            "nonexistent_id",
                            "-q",
                            "kübit nedir?",
                        ]
                    )
                self.assertEqual(code_bad_id, 1)
                self.assertIn("No indexed document found", buf_bad_id.getvalue())

                # Query specific valid doc_id with mocked LLM passes cleanly.
                with patch(
                    "main.generate_answer",
                    return_value="Kübit kullanılır (Kaynak: good.pdf, Sayfa: 1).",
                ):
                    buf_q = io.StringIO()
                    with redirect_stdout(buf_q):
                        code_q = cli_main(
                            [
                                "--db-path",
                                str(db_dir),
                                "--doc-id",
                                doc_id,
                                "--max-distance",
                                "0.95",
                                "-q",
                                "Kuantum kübit?",
                            ]
                        )
                    self.assertEqual(code_q, 0)
                    self.assertIn("good.pdf", buf_q.getvalue())
                    self.assertIn(doc_id, buf_q.getvalue())

    def test_cli_parse_args_ingest_and_list_docs(self):
        args = _parse_args(["--ingest", "a.pdf", "b.pdf", "--list-docs"])
        self.assertEqual(args.ingest_paths, ["a.pdf", "b.pdf"])
        self.assertTrue(args.list_docs)
        self.assertEqual(args.retrieval_mode, "dense")


if __name__ == "__main__":
    unittest.main()

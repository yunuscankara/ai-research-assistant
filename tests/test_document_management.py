import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf

from app.document_manager import (
    DocumentNotFoundError,
    check_documents_integrity,
    delete_document,
    get_document_details,
    list_documents,
    reindex_document,
)
from app.ingestion import ingest_pdf
from app.vector_store import create_vector_store
from main import _parse_args, main as cli_main


def _unit_vector(values: list[float]) -> np.ndarray:
    arr = np.array(values, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def _create_pdf(path: Path, pages_text: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


class _FakeEmbeddingModel:
    """Fast deterministic embedding model for document management tests."""

    def __init__(self):
        self.encode_calls = 0

    def encode(self, texts, normalize_embeddings=True):
        self.encode_calls += 1
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "astronomi" in lowered or "yıldız" in lowered:
                vec = _unit_vector([1.0, 0.0, 0.0])
            elif "tarih" in lowered or "sümer" in lowered:
                vec = _unit_vector([0.0, 1.0, 0.0])
            else:
                vec = _unit_vector([0.0, 0.0, 1.0])
            vectors.append(vec)
        return np.stack(vectors)


class TestDocumentManagement(unittest.TestCase):
    def test_list_zero_and_multiple_documents_and_restart_persistence(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            db_dir = tmp / "chroma"
            col = create_vector_store(persist_directory=str(db_dir))

            self.assertEqual(list_documents(col), [])

            buf_empty = io.StringIO()
            with redirect_stdout(buf_empty):
                code_empty = cli_main(["--db-path", str(db_dir), "--list-docs"])
            self.assertEqual(code_empty, 0)
            self.assertIn("No documents are currently indexed", buf_empty.getvalue())

            pdf_a = tmp / "astronomi.pdf"
            pdf_b = tmp / "tarih.pdf"
            _create_pdf(pdf_a, ["Astronomi yıldızların yapısını inceler."])
            _create_pdf(pdf_b, ["Sümer uygarlığı tarih öncesinde yazı geliştirdi.", "", "Üçüncü sayfa tarih."])

            emb = _FakeEmbeddingModel()
            res_a = ingest_pdf(str(pdf_a), col, emb)
            res_b = ingest_pdf(str(pdf_b), col, emb)

            # Re-open collection to verify metadata persistence across restart.
            reopened = create_vector_store(persist_directory=str(db_dir))
            docs = list_documents(reopened)
            self.assertEqual(len(docs), 2)
            by_name = {d["document_name"]: d for d in docs}

            self.assertEqual(by_name["astronomi.pdf"]["doc_id"], res_a["doc_id"])
            self.assertEqual(by_name["astronomi.pdf"]["page_count"], 1)
            self.assertEqual(by_name["astronomi.pdf"]["chunk_count"], 1)
            self.assertIsNotNone(by_name["astronomi.pdf"]["file_size_bytes"])
            self.assertIsNotNone(by_name["astronomi.pdf"]["indexed_at"])
            self.assertEqual(by_name["astronomi.pdf"]["status"], "indexed")

            self.assertEqual(by_name["tarih.pdf"]["doc_id"], res_b["doc_id"])
            self.assertEqual(by_name["tarih.pdf"]["page_count"], 3)
            self.assertEqual(by_name["tarih.pdf"]["extracted_page_count"], 2)
            self.assertEqual(by_name["tarih.pdf"]["chunk_count"], 2)
            self.assertTrue(by_name["tarih.pdf"]["extraction_warnings"])

            buf_list = io.StringIO()
            with redirect_stdout(buf_list):
                code_list = cli_main(["--db-path", str(db_dir), "--list-docs"])
            self.assertEqual(code_list, 0)
            self.assertIn("astronomi.pdf", buf_list.getvalue())
            self.assertIn("tarih.pdf", buf_list.getvalue())

    def test_document_details_and_missing_document_error(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            db_dir = tmp / "chroma"
            pdf = tmp / "notlar.pdf"
            _create_pdf(pdf, ["Astronomi sayfa 1.", "", "Yıldızlar sayfa 3."])

            col = create_vector_store(persist_directory=str(db_dir))
            emb = _FakeEmbeddingModel()
            res = ingest_pdf(str(pdf), col, emb)

            details = get_document_details(col, res["doc_id"])
            self.assertEqual(details["doc_id"], res["doc_id"])
            self.assertEqual(details["document_name"], "notlar.pdf")
            self.assertEqual(details["file_hash"], res["file_hash"])
            self.assertEqual(details["page_count"], 3)
            self.assertEqual(details["chunk_count"], 2)
            self.assertTrue(details["source_exists"])
            self.assertIsNotNone(details["indexed_at"])
            self.assertIsNotNone(details["last_updated_at"])
            self.assertTrue(any("empty pages" in w.lower() for w in details["extraction_warnings"]))

            with self.assertRaises(DocumentNotFoundError):
                get_document_details(col, "missing_doc_id")

            buf_ok = io.StringIO()
            with redirect_stdout(buf_ok):
                code_ok = cli_main(["--db-path", str(db_dir), "--doc-info", res["doc_id"]])
            self.assertEqual(code_ok, 0)
            self.assertIn(res["file_hash"], buf_ok.getvalue())

            buf_miss = io.StringIO()
            with redirect_stdout(buf_miss):
                code_miss = cli_main(["--db-path", str(db_dir), "--doc-info", "missing_id"])
            self.assertEqual(code_miss, 1)
            self.assertIn("not found", buf_miss.getvalue().lower())

    def test_safe_deletion_confirmation_preserves_unrelated_docs_and_pdf_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            db_dir = tmp / "chroma"
            pdf_a = tmp / "a.pdf"
            pdf_b = tmp / "b.pdf"
            _create_pdf(pdf_a, ["Astronomi verisi sayfa 1.", "Astronomi verisi sayfa 2."])
            _create_pdf(pdf_b, ["Tarih verisi korunmalı."])

            col = create_vector_store(persist_directory=str(db_dir))
            emb = _FakeEmbeddingModel()
            res_a = ingest_pdf(str(pdf_a), col, emb)
            res_b = ingest_pdf(str(pdf_b), col, emb)
            self.assertEqual(col.count(), 3)

            # Without --confirm, CLI shows details and does NOT delete.
            buf_no_conf = io.StringIO()
            with redirect_stdout(buf_no_conf):
                code_no_conf = cli_main(["--db-path", str(db_dir), "--delete-doc", res_a["doc_id"]])
            self.assertEqual(code_no_conf, 1)
            self.assertIn("--confirm", buf_no_conf.getvalue())
            self.assertEqual(col.count(), 3)

            # With --confirm, CLI deletes ONLY doc A and leaves doc B + original PDF file intact.
            buf_conf = io.StringIO()
            with redirect_stdout(buf_conf):
                code_conf = cli_main(
                    ["--db-path", str(db_dir), "--delete-doc", res_a["doc_id"], "--confirm"]
                )
            self.assertEqual(code_conf, 0)
            self.assertIn("Chunks Deleted   : 2", buf_conf.getvalue())
            self.assertTrue(pdf_a.exists())

            # Re-open from disk to confirm persistence of deletion & preservation of doc B.
            reopened = create_vector_store(persist_directory=str(db_dir))
            self.assertEqual(reopened.count(), 1)
            docs_left = list_documents(reopened)
            self.assertEqual(len(docs_left), 1)
            self.assertEqual(docs_left[0]["doc_id"], res_b["doc_id"])

            # Deleting missing doc returns clean not_found report / non-zero CLI exit.
            missing_report = delete_document(reopened, "does_not_exist")
            self.assertFalse(missing_report["deleted"])
            self.assertEqual(missing_report["status"], "not_found")

    def test_reindex_unchanged_modified_and_missing_original_pdf(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            db_dir = tmp / "chroma"
            pdf_a = tmp / "astronomi.pdf"
            pdf_b = tmp / "tarih.pdf"
            _create_pdf(pdf_a, ["Astronomi ilk baskı."])
            _create_pdf(pdf_b, ["Sümer tarihi değişmeyecek."])

            col = create_vector_store(persist_directory=str(db_dir))
            emb = _FakeEmbeddingModel()
            res_a = ingest_pdf(str(pdf_a), col, emb)
            res_b = ingest_pdf(str(pdf_b), col, emb)
            calls_before = emb.encode_calls

            # Re-indexing unchanged document avoids unnecessary embedding work.
            unchanged = reindex_document(col, res_a["doc_id"], emb)
            self.assertEqual(unchanged["status"], "unchanged")
            self.assertFalse(unchanged["updated"])
            self.assertEqual(emb.encode_calls, calls_before)
            self.assertEqual(unchanged["old_chunk_count"], 1)
            self.assertEqual(unchanged["new_chunk_count"], 1)

            # Modify PDF A -> updates only doc A, preserves doc B and original indexed_at.
            _create_pdf(pdf_a, ["Astronomi ikinci baskı sayfa 1.", "Yıldız evrimi sayfa 2."])
            with patch("main.load_embedding_model", return_value=emb):
                buf_upd = io.StringIO()
                with redirect_stdout(buf_upd):
                    code_upd = cli_main(
                        ["--db-path", str(db_dir), "--reindex-doc", res_a["doc_id"]]
                    )
            self.assertEqual(code_upd, 0)
            self.assertIn("Status           : UPDATED", buf_upd.getvalue())
            self.assertIn("Chunk Count      : 1 -> 2", buf_upd.getvalue())

            reopened = create_vector_store(persist_directory=str(db_dir))
            self.assertEqual(reopened.count(), 3)
            docs_after = {d["document_name"]: d for d in list_documents(reopened)}
            new_a_id = docs_after["astronomi.pdf"]["doc_id"]
            self.assertNotEqual(new_a_id, res_a["doc_id"])
            self.assertEqual(docs_after["astronomi.pdf"]["indexed_at"], res_a["indexed_at"])
            self.assertEqual(docs_after["tarih.pdf"]["doc_id"], res_b["doc_id"])
            self.assertEqual(docs_after["tarih.pdf"]["chunk_count"], 1)

            # Delete original PDF A from disk -> reindex fails cleanly WITHOUT deleting records.
            pdf_a.unlink()
            with self.assertRaises(FileNotFoundError):
                reindex_document(reopened, new_a_id, emb)
            self.assertEqual(reopened.count(), 3)
            self.assertEqual(get_document_details(reopened, new_a_id)["chunk_count"], 2)

    def test_integrity_check_valid_and_inconsistent_records_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            db_dir = tmp / "chroma"
            pdf_ok = tmp / "valid.pdf"
            _create_pdf(pdf_ok, ["Astronomi geçerli içerik."])

            col = create_vector_store(persist_directory=str(db_dir))
            emb = _FakeEmbeddingModel()
            res = ingest_pdf(str(pdf_ok), col, emb)

            clean_report = check_documents_integrity(col)
            self.assertTrue(clean_report["healthy"])
            self.assertEqual(clean_report["issues"], [])
            self.assertEqual(clean_report["total_documents"], 1)
            self.assertEqual(clean_report["total_chunks"], 1)

            # Inject synthetic corrupted / orphaned / inconsistent / duplicate records into test DB.
            vec = _unit_vector([1.0, 0.0, 0.0]).tolist()
            col.upsert(
                ids=[
                    "orphan_no_docid",
                    "otherdoc_chunk_0",
                    f"{res['doc_id']}_chunk_99",
                    "dupdoc1_chunk_0",
                ],
                documents=["Orphan", "Mismatched prefix", "Bad page & dup index", "Dup hash"],
                embeddings=[vec, vec, vec, vec],
                metadatas=[
                    {"source": "x.pdf", "page_number": 1},  # missing doc_id -> orphaned
                    {
                        "doc_id": "real_doc_id",
                        "document_name": "b.pdf",
                        "doc_hash": "hash_b",
                        "page_number": 1,
                        "chunk_index": 0,
                    },  # prefix != doc_id -> orphaned
                    {
                        "doc_id": res["doc_id"],
                        "document_name": "renamed_mismatch.pdf",
                        "doc_hash": "conflicting_hash",
                        "file_hash": "conflicting_hash",
                        "page_number": 0,
                        "chunk_index": 0,
                    },  # invalid page, duplicate chunk_index, inconsistent metadata
                    {
                        "doc_id": "dupdoc1",
                        "document_name": "valid_copy.pdf",
                        "doc_hash": res["file_hash"],
                        "file_hash": res["file_hash"],
                        "page_number": 1,
                        "chunk_index": 0,
                    },  # duplicate SHA-256 hash across doc_ids
                ],
            )
            pdf_ok.unlink()

            count_before = col.count()
            broken_report = check_documents_integrity(col)
            self.assertFalse(broken_report["healthy"])
            # Integrity check MUST remain read-only.
            self.assertEqual(col.count(), count_before)

            issue_types = {issue["type"] for issue in broken_report["issues"]}
            self.assertIn("orphaned_chunk", issue_types)
            self.assertIn("invalid_page_number", issue_types)
            self.assertIn("duplicate_chunk_index", issue_types)
            self.assertIn("inconsistent_document_metadata", issue_types)
            self.assertIn("duplicate_file_hash", issue_types)
            self.assertIn("missing_source_file", issue_types)

            buf_chk = io.StringIO()
            with redirect_stdout(buf_chk):
                code_chk = cli_main(["--db-path", str(db_dir), "--check-docs"])
            self.assertEqual(code_chk, 1)
            self.assertIn("Healthy          : False", buf_chk.getvalue())

    def test_cli_argument_validation_and_mutual_exclusion(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                _parse_args(["--confirm"])
            with self.assertRaises(SystemExit):
                _parse_args(["--delete-doc", "abc", "--doc-info", "abc"])
            with self.assertRaises(SystemExit):
                _parse_args(["--delete-doc", "abc", "--query", "hello"])
            with self.assertRaises(SystemExit):
                _parse_args(["--check-docs", "--ingest", "a.pdf"])
            with self.assertRaises(SystemExit):
                _parse_args(["--doc-info", "abc", "--pdf", "a.pdf"])

        valid_reindex = _parse_args(["--reindex-doc", "abc123", "--pdf", "moved.pdf"])
        self.assertEqual(valid_reindex.reindex_doc_id, "abc123")
        self.assertEqual(valid_reindex.pdf_paths, ["moved.pdf"])


if __name__ == "__main__":
    unittest.main()

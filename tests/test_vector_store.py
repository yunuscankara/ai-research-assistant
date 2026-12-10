import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.vector_store import (
    add_chunks_to_store,
    create_vector_store,
    filter_results_by_distance,
    is_document_indexed,
    search_similar_chunks,
)


def _unit_vector(values: list[float]) -> np.ndarray:
    arr = np.array(values, dtype=np.float32)
    return arr / np.linalg.norm(arr)


class TestVectorStore(unittest.TestCase):
    def test_multiple_documents_persist_without_overwriting_each_other(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            col = create_vector_store(persist_directory=tmp_dir, collection_name="test_col")

            chunks_a = [
                {"text": "Alpha document chunk 1", "page_number": 1, "source": "alpha.pdf"},
                {"text": "Alpha document chunk 2", "page_number": 2, "source": "alpha.pdf"},
            ]
            emb_a = np.stack([_unit_vector([1.0, 0.0, 0.0]), _unit_vector([0.9, 0.1, 0.0])])
            stored_a = add_chunks_to_store(
                chunks_a, emb_a, col, source="alpha.pdf", doc_hash="hash_alpha", source_path="docs/alpha.pdf"
            )
            self.assertTrue(stored_a)
            self.assertEqual(col.count(), 2)

            chunks_b = [
                {"text": "Beta document chunk 1", "page_number": 1, "source": "beta.pdf"},
            ]
            emb_b = np.stack([_unit_vector([0.0, 1.0, 0.0])])
            stored_b = add_chunks_to_store(
                chunks_b, emb_b, col, source="beta.pdf", doc_hash="hash_beta", source_path="docs/beta.pdf"
            )
            self.assertTrue(stored_b)
            self.assertEqual(col.count(), 3)

            # Re-open PersistentClient from disk and verify both documents remain intact.
            reopened = create_vector_store(persist_directory=tmp_dir, collection_name="test_col")
            self.assertEqual(reopened.count(), 3)
            all_records = reopened.get(include=["metadatas"])
            sources = {meta["source"] for meta in all_records["metadatas"]}
            self.assertEqual(sources, {"alpha.pdf", "beta.pdf"})
            self.assertEqual(len(set(all_records["ids"])), 3)

    def test_reindexing_unchanged_document_skips_without_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            col = create_vector_store(persist_directory=tmp_dir, collection_name="test_col")
            chunks = [{"text": "Same content", "page_number": 1, "source": "doc.pdf"}]
            emb = np.stack([_unit_vector([1.0, 0.0, 0.0])])

            first = add_chunks_to_store(
                chunks, emb, col, source="doc.pdf", doc_hash="same_hash", source_path="doc.pdf"
            )
            second = add_chunks_to_store(
                chunks, emb, col, source="doc.pdf", doc_hash="same_hash", source_path="doc.pdf"
            )

            self.assertTrue(first)
            self.assertFalse(second)
            self.assertTrue(is_document_indexed(col, doc_hash="same_hash", source="doc.pdf"))
            self.assertEqual(col.count(), 1)

    def test_updating_modified_document_replaces_only_that_document(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            col = create_vector_store(persist_directory=tmp_dir, collection_name="test_col")
            emb1 = np.stack([_unit_vector([1.0, 0.0, 0.0])])
            emb2 = np.stack([_unit_vector([0.0, 1.0, 0.0])])

            add_chunks_to_store(
                [{"text": "Doc A v1", "page_number": 1, "source": "a.pdf"}],
                emb1,
                col,
                source="a.pdf",
                doc_hash="hash_v1",
                source_path="a.pdf",
            )
            add_chunks_to_store(
                [{"text": "Doc B stays", "page_number": 1, "source": "b.pdf"}],
                emb2,
                col,
                source="b.pdf",
                doc_hash="hash_b",
                source_path="b.pdf",
            )

            # Update a.pdf with new hash and 2 chunks.
            emb1_v2 = np.stack([_unit_vector([1.0, 0.0, 0.0]), _unit_vector([0.8, 0.2, 0.0])])
            add_chunks_to_store(
                [
                    {"text": "Doc A v2 p1", "page_number": 1, "source": "a.pdf"},
                    {"text": "Doc A v2 p2", "page_number": 2, "source": "a.pdf"},
                ],
                emb1_v2,
                col,
                source="a.pdf",
                doc_hash="hash_v2",
                source_path="a.pdf",
            )

            records = col.get(include=["documents", "metadatas"])
            self.assertEqual(col.count(), 3)
            self.assertIn("Doc B stays", records["documents"])
            self.assertNotIn("Doc A v1", records["documents"])
            self.assertIn("Doc A v2 p1", records["documents"])

    def test_copied_production_db_preserves_existing_records_when_adding_second_doc(self):
        prod_db = Path("chroma_db")
        if not prod_db.exists():
            self.skipTest("Production chroma_db directory not found.")

        with tempfile.TemporaryDirectory() as tmp_dir:
            copied_db = Path(tmp_dir) / "chroma_copy"
            shutil.copytree(prod_db, copied_db)

            col = create_vector_store(persist_directory=str(copied_db))
            initial_count = col.count()
            self.assertGreater(initial_count, 0)

            # Fetch existing dimension dynamically (384 for MiniLM) to add a second doc safely.
            sample = col.get(limit=1, include=["embeddings"])
            dim = len(sample["embeddings"][0])
            vec = np.zeros((1, dim), dtype=np.float32)
            vec[0, 0] = 1.0

            added = add_chunks_to_store(
                [{"text": "Second test document", "page_number": 1, "source": "second.pdf"}],
                vec,
                col,
                source="second.pdf",
                doc_hash="second_hash_123",
                source_path="second.pdf",
            )
            self.assertTrue(added)
            self.assertEqual(col.count(), initial_count + 1)

    def test_distance_filtering_removes_irrelevant_chunks(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            col = create_vector_store(persist_directory=tmp_dir, collection_name="test_col")
            chunks = [
                {"text": "Close match", "page_number": 1, "source": "doc.pdf"},
                {"text": "Far mismatch", "page_number": 2, "source": "doc.pdf"},
            ]
            embeddings = np.stack([
                _unit_vector([1.0, 0.0, 0.0]),
                _unit_vector([0.0, 1.0, 0.0]),
            ])
            add_chunks_to_store(chunks, embeddings, col, source="doc.pdf", doc_hash="h1")

            query_vec = _unit_vector([0.98, 0.2, 0.0])
            filtered = search_similar_chunks(
                query_vec, col, n_results=5, max_distance=0.30
            )
            self.assertEqual(len(filtered["documents"][0]), 1)
            self.assertEqual(filtered["documents"][0][0], "Close match")

            unfiltered = search_similar_chunks(
                query_vec, col, n_results=5, max_distance=None
            )
            self.assertEqual(len(unfiltered["documents"][0]), 2)
            evidence = filter_results_by_distance(unfiltered, max_distance=0.30)
            self.assertEqual(len(evidence), 1)
            self.assertLessEqual(evidence[0]["distance"], 0.30)


if __name__ == "__main__":
    unittest.main()

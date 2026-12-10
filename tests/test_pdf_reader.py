import tempfile
import unittest
from pathlib import Path

import pymupdf

from app.pdf_reader import compute_file_hash, extract_pages_from_pdf


def _create_pdf(path: Path, pages_text: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


class TestPdfReader(unittest.TestCase):
    def test_extract_pages_preserves_page_numbers_and_source(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_path = Path(tmp_dir) / "sample_doc.pdf"
            _create_pdf(pdf_path, ["First page text.", "", "Third page text."])

            pages = extract_pages_from_pdf(str(pdf_path))
            self.assertEqual(len(pages), 2)
            self.assertEqual(pages[0]["page_number"], 1)
            self.assertEqual(pages[1]["page_number"], 3)
            self.assertEqual(pages[0]["source"], "sample_doc.pdf")
            self.assertIn("First page text.", pages[0]["text"])

    def test_compute_file_hash_is_deterministic_and_content_sensitive(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_a = Path(tmp_dir) / "a.pdf"
            pdf_b = Path(tmp_dir) / "b.pdf"
            _create_pdf(pdf_a, ["Identical content"])
            _create_pdf(pdf_b, ["Modified content"])

            hash_a1 = compute_file_hash(str(pdf_a))
            hash_a2 = compute_file_hash(str(pdf_a))
            hash_b = compute_file_hash(str(pdf_b))

            self.assertEqual(hash_a1, hash_a2)
            self.assertNotEqual(hash_a1, hash_b)

    def test_missing_empty_and_corrupted_pdf_raise_errors(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_path = Path(tmp_dir) / "does_not_exist.pdf"
            with self.assertRaises(FileNotFoundError):
                extract_pages_from_pdf(str(missing_path))

            empty_pdf = Path(tmp_dir) / "empty.pdf"
            _create_pdf(empty_pdf, [""])
            with self.assertRaises(ValueError):
                extract_pages_from_pdf(str(empty_pdf))

            corrupted_pdf = Path(tmp_dir) / "corrupted.pdf"
            corrupted_pdf.write_text("not a real pdf binary", encoding="utf-8")
            with self.assertRaises(ValueError):
                extract_pages_from_pdf(str(corrupted_pdf))


if __name__ == "__main__":
    unittest.main()

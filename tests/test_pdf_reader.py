import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

from app.pdf_reader import (
    compute_file_hash,
    extract_document_with_report,
    extract_pages_from_pdf,
)


def _create_pdf(path: Path, pages_text: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


def _create_table_pdf(path: Path) -> None:
    """Create a synthetic PDF containing a prose paragraph and a bordered 2x3 table."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 60), "Introductory paragraph outside the table.")

    # Draw a 3-row x 2-column bordered table from x=72..372, y=100..190.
    x_cols = [72, 222, 372]
    y_rows = [100, 130, 160, 190]
    for y in y_rows:
        page.draw_line((x_cols[0], y), (x_cols[-1], y))
    for x in x_cols:
        page.draw_line((x, y_rows[0]), (x, y_rows[-1]))

    cells = [
        ["Department", "Quota"],
        ["Engineering", "25"],
        ["Analytics", "15"],
    ]
    for r_idx, row in enumerate(cells):
        for c_idx, val in enumerate(row):
            page.insert_text((x_cols[c_idx] + 8, y_rows[r_idx] + 20), val)

    doc.save(str(path))
    doc.close()


def _create_merged_table_pdf(path: Path) -> None:
    """Create a synthetic PDF containing a 3-row table with a vertically merged cell."""
    doc = pymupdf.open()
    page = doc.new_page()

    x_cols = [72, 260, 380]
    y_top, y_hdr, y_r1, y_r2, y_bot = 100, 130, 160, 190, 220

    # Horizontal borders: skip y_r1 on column 1 so "135" spans rows 1 and 2 vertically.
    page.draw_line((x_cols[0], y_top), (x_cols[-1], y_top))
    page.draw_line((x_cols[0], y_hdr), (x_cols[-1], y_hdr))
    page.draw_line((x_cols[0], y_r1), (x_cols[1], y_r1))
    page.draw_line((x_cols[0], y_r2), (x_cols[-1], y_r2))
    page.draw_line((x_cols[0], y_bot), (x_cols[-1], y_bot))

    for x in x_cols:
        page.draw_line((x, y_top), (x, y_bot))

    page.insert_text((x_cols[0] + 8, y_top + 20), "Grup")
    page.insert_text((x_cols[1] + 8, y_top + 20), "Kontenjan")
    page.insert_text((x_cols[0] + 8, y_hdr + 20), "Grup A")
    page.insert_text((x_cols[0] + 8, y_r1 + 20), "Grup B")
    page.insert_text((x_cols[1] + 8, y_hdr + 35), "135")
    page.insert_text((x_cols[0] + 8, y_r2 + 20), "Grup C")
    page.insert_text((x_cols[1] + 8, y_r2 + 20), "10")

    doc.save(str(path))
    doc.close()


class TestPdfReader(unittest.TestCase):
    def test_extract_pages_preserves_page_numbers_and_source(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_path = Path(tmp_dir) / "sample_doc.pdf"
            _create_pdf(pdf_path, ["First page text.", "", "Third page text."])

            report = extract_document_with_report(str(pdf_path))
            pages = report["pages"]
            self.assertEqual(len(pages), 2)
            self.assertEqual(pages[0]["page_number"], 1)
            self.assertEqual(pages[1]["page_number"], 3)
            self.assertEqual(pages[0]["source"], "sample_doc.pdf")
            self.assertEqual(report["empty_pages"], [2])
            self.assertEqual(report["failed_pages"], [])
            self.assertIn("First page text.", pages[0]["text"])

    def test_extracts_bordered_table_as_structured_markdown(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_path = Path(tmp_dir) / "table_doc.pdf"
            _create_table_pdf(pdf_path)

            pages = extract_pages_from_pdf(str(pdf_path))
            self.assertEqual(len(pages), 1)
            page = pages[0]
            self.assertTrue(page["has_tables"])
            self.assertEqual(page["tables_count"], 1)
            self.assertIn("[TABLO]", page["text"])
            self.assertIn("| Department | Quota |", page["text"])
            self.assertIn("| Engineering | 25 |", page["text"])
            self.assertIn("| Analytics | 15 |", page["text"])
            self.assertIn("Introductory paragraph outside the table.", page["text"])

    def test_merged_cell_table_preserves_merged_marker(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_path = Path(tmp_dir) / "merged_table.pdf"
            _create_merged_table_pdf(pdf_path)

            pages = extract_pages_from_pdf(str(pdf_path))
            self.assertEqual(len(pages), 1)
            text = pages[0]["text"]
            self.assertIn("[TABLO]", text)
            self.assertIn("135 (birleşik hücre)", text)
            self.assertIn("| Grup C | 10 |", text)

    def test_kvkk_sample_pdf_extraction_and_empty_page_report(self):
        sample_pdf = Path("data/sample.pdf")
        if not sample_pdf.exists():
            self.skipTest("data/sample.pdf is not available.")

        report = extract_document_with_report(str(sample_pdf))
        self.assertEqual(report["extraction_method"], "pymupdf")
        self.assertEqual(report["total_pages"], 64)
        self.assertEqual(len(report["pages"]), 63)
        self.assertEqual(report["empty_pages"], [63])
        self.assertEqual(report["failed_pages"], [])

        pages_by_num = {p["page_number"]: p for p in report["pages"]}
        self.assertIn("Yayın No : 113", pages_by_num[1]["text"])
        self.assertIn(
            "Üretken Yapay Zekâ ve Kişisel Verilerin Korunması Rehberi",
            pages_by_num[4]["text"],
        )
        self.assertIn("6698 sayılı Kanun", pages_by_num[24]["text"])

    def test_falls_back_to_pypdf_when_pymupdf_open_fails(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_path = Path(tmp_dir) / "fallback.pdf"
            _create_pdf(pdf_path, ["Fallback readable text."])

            with patch("app.pdf_reader.pymupdf.open", side_effect=RuntimeError("mock fitz failure")):
                report = extract_document_with_report(str(pdf_path))

            self.assertEqual(report["extraction_method"], "pypdf_fallback")
            self.assertEqual(len(report["pages"]), 1)
            self.assertIn("Fallback readable text.", report["pages"][0]["text"])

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

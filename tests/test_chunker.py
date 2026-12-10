import re
import unittest
from pathlib import Path

from app.chunker import split_pages_into_chunks, split_text_into_chunks
from app.pdf_reader import extract_pages_from_pdf


class TestChunker(unittest.TestCase):
    def test_chunks_never_exceed_chunk_size_with_overlap(self):
        text = (
            "Birinci paragraf araştırma belgelerinin işlenmesi hakkındadır. "
            "Doğal dil işleme sistemlerinde metin parçalama kalitesi arama başarısını doğrudan etkiler. "
            "İkinci cümle de aynı şekilde önemli ayrıntılar ve sayısal bilgiler içerir.\n\n"
            "İkinci paragraf uzun bir teknik açıklamadan oluşmaktadır. "
            "Vektör veritabanları anlamsal benzerlik araması yaparken bağlam bütünlüğünün korunması gerekir. "
            "Bu nedenle örtüşme miktarı toplam parça sınırını aşmamalıdır ve kelimeler bölünmemelidir."
        )
        chunk_size = 150
        overlap = 40
        chunks = split_text_into_chunks(text, chunk_size=chunk_size, overlap=overlap)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), chunk_size)

    def test_no_mid_word_cuts_across_chunks_and_sample_pdf(self):
        sample_pdf = Path("data/sample.pdf")
        if not sample_pdf.exists():
            self.skipTest("data/sample.pdf is not available.")

        pages = extract_pages_from_pdf(str(sample_pdf))
        chunks = split_pages_into_chunks(pages, chunk_size=800, overlap=100)

        self.assertGreater(len(chunks), 0)
        for chunk in chunks:
            self.assertLessEqual(len(chunk["text"]), 800)
            self.assertGreaterEqual(len(chunk["text"]), 100)

        # Verify each page's chunk starts and ends cleanly on word boundaries relative to page text.
        pages_by_num = {p["page_number"]: p["text"] for p in pages}
        for chunk in chunks:
            page_text = pages_by_num[chunk["page_number"]]
            first_word = chunk["text"].split()[0]
            last_word = chunk["text"].split()[-1]
            self.assertRegex(
                page_text,
                rf"(?:^|\s){re.escape(first_word)}(?:\s|$)",
                msg=f"First word '{first_word}' appears cut mid-word in page {chunk['page_number']}",
            )
            self.assertRegex(
                page_text,
                rf"(?:^|\s){re.escape(last_word)}(?:\s|$)",
                msg=f"Last word '{last_word}' appears cut mid-word in page {chunk['page_number']}",
            )

    def test_turkish_ordinals_and_abbreviations_not_falsely_split(self):
        text = (
            "Türk Ceza Kanunu'nun 53. maddesi çerçevesinde değerlendirme yapılır. "
            "Ayrıca 1. bölüm ve 2. bölüm konuları vb. başlıklar Dr. Ahmet Yılmaz tarafından "
            "incelendi. Bu ikinci cümle ayrı olmalıdır."
        )
        chunks = split_text_into_chunks(
            text, chunk_size=140, overlap=20, min_chunk_size=30
        )

        # Ensure "53." is never stranded at the end of a chunk separated from "maddesi".
        for chunk in chunks:
            self.assertFalse(
                chunk.rstrip().endswith("53."),
                msg=f"Ordinal '53.' was falsely split in chunk: {chunk!r}",
            )
            self.assertFalse(
                chunk.rstrip().endswith("1."),
                msg=f"Ordinal '1.' was falsely split in chunk: {chunk!r}",
            )

    def test_avoids_tiny_orphan_trailing_chunks(self):
        text = (
            "Bu uzun paragraf birinci parçayı neredeyse tamamen dolduracak şekilde yazılmıştır "
            "ve devamında kısa bir son cümle yer almaktadır.\n\n"
            "Kısa son ek."
        )
        chunks = split_text_into_chunks(
            text, chunk_size=160, overlap=0, min_chunk_size=40
        )
        for chunk in chunks:
            self.assertGreaterEqual(len(chunk), 40)
            self.assertLessEqual(len(chunk), 160)

    def test_preserves_page_and_source_metadata(self):
        pages = [
            {"page_number": 1, "text": "Sayfa bir içeriği.", "source": "doc_a.pdf"},
            {"page_number": 2, "text": "Sayfa iki içeriği.", "source": "doc_a.pdf"},
        ]
        chunks = split_pages_into_chunks(pages, chunk_size=200, overlap=20)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["page_number"], 1)
        self.assertEqual(chunks[1]["page_number"], 2)
        self.assertEqual(chunks[0]["source"], "doc_a.pdf")

    def test_oversized_table_preserves_headers_and_complete_rows(self):
        table_text = (
            "[TABLO]\n"
            "| SINAV GRUP ADI | LİSANS BÖLÜM ADI |\n"
            "| --- | --- |\n"
            "| Bilgisayar, Bilişim ve Yapay Zekâ | "
            "Bilgi Güvenliği Teknolojisi, Bilgisayar Bilimleri, Bilgisayar Mühendisliği, "
            "Bilişim Sistemleri ve Teknolojileri, Veri Bilimi ve Analitiği, Yapay Zekâ Mühendisliği |\n"
            "| Nicel, Analitik ve Endüstri | "
            "Ekonometri, Endüstri Mühendisliği, İstatistik, İşletme Mühendisliği, Matematik, "
            "Matematik Mühendisliği, Yönetim Bilişim Sistemleri |"
        )
        chunks = split_text_into_chunks(table_text, chunk_size=350, overlap=50)
        self.assertEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 350)
            self.assertIn("| SINAV GRUP ADI | LİSANS BÖLÜM ADI |", chunk)
        self.assertIn("Bilgisayar, Bilişim ve Yapay Zekâ", chunks[0])
        self.assertIn("Nicel, Analitik ve Endüstri", chunks[1])
        self.assertIn("Matematik Mühendisliği", chunks[1])

    def test_invalid_parameters_raise_value_error(self):
        with self.assertRaises(ValueError):
            split_text_into_chunks("test", chunk_size=0, overlap=0)
        with self.assertRaises(ValueError):
            split_text_into_chunks("test", chunk_size=100, overlap=-1)
        with self.assertRaises(ValueError):
            split_text_into_chunks("test", chunk_size=100, overlap=100)


if __name__ == "__main__":
    unittest.main()

# AI Research Assistant

A local Retrieval-Augmented Generation (RAG) system that extracts text and structured tables from PDF documents, indexes them persistently into ChromaDB, retrieves distance-filtered evidence, generates grounded answers via Ollama (`qwen2.5:3b`), and evaluates retrieval and answer quality against a Golden Dataset.

## Project Overview

AI Research Assistant allows users to index one or more PDF documents locally and ask questions over their contents with traceable source and page attribution. The project emphasizes pipeline reliability, explicit evidence/answer separation, unanswerable-query rejection, and measurable evaluation rather than blind LLM generation.

Key capabilities:
- **PDF & Table Extraction:** Uses PyMuPDF (`pymupdf`) to extract ordered text blocks and structured Markdown tables (`[TABLO]`), with automatic `pypdf` fallback and empty/failed page reporting.
- **Turkish-Aware Chunking:** Preserves word boundaries, Turkish ordinals (`1.`, `53.`), and abbreviations while keeping every chunk within `chunk_size`.
- **Incremental Persistence:** Stores documents in ChromaDB using SHA-256 content hashes and deterministic chunk IDs so unchanged files are not re-embedded and multiple PDFs coexist without overwriting one another.
- **Similarity Filtering & Grounding:** Filters retrieved chunks using a configurable cosine distance threshold (`RAG_MAX_DISTANCE`), rejects low-relevance queries before calling the LLM, and verifies cited sources against retrieved evidence.
- **Evaluation Framework:** Measures retrieval (`Recall@K`, `MRR`, `Hit Rate@K`, `Relevant Chunk Precision@K`) separately from answer quality (`Answer Support`, `Citation Correctness`, `Answerable Success Rate`, `Unanswerable Rejection Rate`).

## Architecture

```text
ai-research-assistant/
├── app/
│   ├── __init__.py
│   ├── config.py          # Centralized environment-backed configuration
│   ├── pdf_reader.py      # PyMuPDF text & Markdown table extraction + pypdf fallback
│   ├── chunker.py         # Bounded word/sentence-aware Turkish text chunking
│   ├── embedding.py       # SentenceTransformer loader & L2-normalized embeddings
│   ├── vector_store.py    # Persistent multi-doc ChromaDB + cosine distance filtering
│   ├── llm.py             # Document-independent Ollama prompt, health check & inference
│   └── evaluation.py      # Independent Retrieval & Answer Quality evaluation runner
├── eval/
│   ├── golden_dataset.json
│   └── results/
├── tests/
│   ├── test_chunker.py
│   ├── test_pdf_reader.py
│   ├── test_vector_store.py
│   ├── test_rag_pipeline.py
│   ├── test_evaluation.py
│   └── test_ollama_integration.py
├── data/
│   └── sample.pdf
├── main.py                # CLI entrypoint for indexing and Q&A
├── requirements.txt
└── README.md
```

## PDF Processing

Document ingestion in `app/pdf_reader.py` prioritizes **PyMuPDF** (`extract_document_with_report` / `extract_pages_from_pdf`):
- Detects tables using `page.find_tables()`, resolves vertically merged cell bounding boxes (`(birleşik hücre)`), merges split-border micro-rows, and formats tables as Markdown under a `[TABLO]` header.
- Filters raw text blocks overlapping table bounding boxes so table content is not duplicated as unstructured text, preserving natural vertical reading order.
- Preserves `page_number` (1-indexed), `source`, `tables_count`, and extraction method metadata.
- Reports `empty_pages` and `failed_pages`; raises explicit errors on missing, encrypted, corrupted, or image-only (OCR-needed) PDFs.
- Falls back automatically to `pypdf` (`_extract_with_pypdf`) if PyMuPDF fails to open or extract a document.

## RAG Pipeline

1. **Configuration (`app/config.py`):** Centralizes defaults (`EMBEDDING_MODEL_NAME`, `OLLAMA_URL`, `OLLAMA_MODEL`, `CHROMA_DB_PATH`, `RAG_CHUNK_SIZE=800`, `RAG_CHUNK_OVERLAP=100`, `RAG_TOP_K=5`, `RAG_MAX_DISTANCE=0.50`).
2. **Indexing (`index_document` in `main.py`):** Computes a SHA-256 hash (`compute_file_hash`). If `(source, doc_hash)` is already stored in ChromaDB, indexing and embedding are skipped. Updated files replace only their own stale chunks.
3. **Embedding (`app/embedding.py`):** Uses `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions, L2-normalized), preferring local HuggingFace cache when offline.
4. **Retrieval & Thresholding (`app/vector_store.py`):** Queries top-`K` candidates using cosine distance, then filters by `max_distance`. If zero chunks pass the threshold, `run_rag_query` returns an insufficient-evidence message **without calling the LLM**.
5. **Context Formatting & Answer Generation (`main.py`, `app/llm.py`):** Every retrieved chunk is labeled `[Kanıt i | Kaynak: <file> | Sayfa: <page>]`. A general-purpose system prompt instructs `qwen2.5:3b` to answer strictly from context, cite exact source/page headers, and refuse unsupported claims. Post-processing (`extract_traceable_citations`) lists only citations actually appearing in both the answer and retrieved evidence, keeping retrieved evidence visually separate from generated output.

### Running the CLI

```bash
source .venv/bin/activate
python main.py --pdf data/sample.pdf
```

Useful options:

```bash
# Index multiple PDFs and ask a question non-interactively
python main.py --pdf data/sample.pdf --pdf data/other.pdf -q "Sınav ücreti ne kadardır?"

# Query already-indexed ChromaDB with a custom distance threshold
python main.py --skip-index --max-distance 0.45 -q "Sınav süresi kaç dakikadır?"
```

## Golden Dataset

`eval/golden_dataset.json` contains **18 curated questions** grounded directly in `data/sample.pdf` (*Ziraat Bankası Uzman Yardımcısı İşe Alım Sınavı Başvuru Koşulları*):
- **Direct factual (`direct`, 4):** Single-fact lookups (hiring count, exam date/time, fee, entry document).
- **Multi-fact (`multi_fact`, 3):** Answers spanning multiple sentences or pages (training + diploma + 3-year lock, passing thresholds + interview multiplier, application window + photo + refund rule).
- **Semantic (`semantic`, 3):** Paraphrased queries without exact surface wording (age/graduation criteria, late arrival & prohibited items, objection procedure).
- **Table-based (`table`, 4):** Questions answered from extracted PDF tables (question distribution, group quotas, degree-to-group mapping, EK-1 exam topics).
- **Unanswerable (`unanswerable_missing` & `unanswerable_insufficient`, 4):** Out-of-document questions (starting salary, apple pie recipe) and partial-overlap traps where specific details are absent (exact interview date/building, General Directorate street address/metro).

## Evaluation Metrics

Implemented in `app/evaluation.py`, evaluating **Retrieval** independently of **Answer Quality**:

### Retrieval Metrics (LLM-Independent)
- **`Recall@K`:** Fraction of a question's `relevant_evidence` phrases found inside top-`K` chunks matching `expected_source` and `expected_pages`, macro-averaged across answerable questions.
- **`MRR` (Mean Reciprocal Rank):** Mean of `1 / rank` of the first relevant chunk within top-`K`.
- **`Hit Rate@K`:** Fraction of answerable questions retrieving at least one relevant chunk in top-`K`.
- **`Relevant Chunk Precision@K`:** Mean fraction of top-`K` retrieved chunks that are relevant for answerable questions.

### Answer Quality Metrics
- **`Answerable Success Rate`:** Fraction of answerable questions that received a non-abstaining answer covering at least 60% of `expected_answer_facts` AND passing groundedness support.
- **`Unanswerable Rejection Rate`:** Fraction of unanswerable questions properly rejected—either pre-LLM via similarity threshold (`Pre-LLM Threshold Rejection`) or by explicit LLM abstention.
- **`Answer Support / Groundedness`:** Heuristic lexical stem-prefix and numeric token verification comparing the generated answer against the retrieved context blocks (`support_score >= 0.65` and zero unsupported numbers).
- **`Citation Correctness`:** Verifies that citations in the answer trace back to retrieved evidence without fabricated pages and match `expected_source` / `expected_pages`.

## Running Evaluation

Evaluation runs against an isolated temporary ChromaDB so it never modifies production `./chroma_db`:

```bash
# Retrieval-only evaluation (fast, deterministic, no Ollama needed)
python -m app.evaluation

# Full evaluation including live Ollama answer generation (when Ollama is running)
python -m app.evaluation --run-llm

# Custom threshold or top-k
python -m app.evaluation --top-k 5 --max-distance 0.50 --output eval/results/evaluation_report.json
```

**Interpreting results:**
- Low `Recall@K` or `MRR` with good `Answer Support` points to a chunking or dense-retrieval gap (e.g., dense embeddings struggling on wide multi-item table rows).
- High `Pre-LLM Threshold Rejection` on unanswerable questions shows the distance threshold blocks irrelevant queries before spending LLM inference; lowering `max_distance` reduces false positives on lexical traps but may filter valid borderline matches (`q12`/`q13`).
- JSON reports are saved to `eval/results/evaluation_report.json` for repeatable comparison across runs.

## Ollama Setup

1. Install Ollama from [ollama.com](https://ollama.com).
2. Pull the configured language model:
   ```bash
   ollama pull qwen2.5:3b
   ```
3. Ensure the Ollama service is running (`http://localhost:11434`):
   ```bash
   ollama serve
   ```
4. Verify model availability or run live integration tests:
   ```bash
   python -m unittest tests/test_ollama_integration.py -v
   ```
   *(If Ollama is not running, live Ollama tests are automatically skipped rather than failing or faking results.)*

## Running Tests

Run the full automated test suite (uses temporary files and temporary ChromaDB directories):

```bash
python -m unittest discover -s tests -v
```

## Known Limitations

- **Dense-only retrieval on wide tables:** Dense multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) can struggle on single dense table rows containing many specialized terms (e.g., matching one degree name among 7–10 listed in a single table cell). Hybrid search (BM25 + dense) and reranking are not yet implemented.
- **No OCR for scanned PDFs:** Image-only PDFs without an extractable text layer raise a `ValueError`.
- **Page-scoped chunking:** Chunks do not currently span across page boundaries.
- **Heuristic evaluation limits:** Automated `Recall@K` uses normalized substring matching against Golden Dataset evidence snippets, and `Answer Support` uses lexical/numeric overlap rather than semantic NLI/human judging, so subtle logical inversions or row-column misattributions require human review.
- **Terminal-only interface:** No web UI, FastAPI server, or conversational memory is included in the current phase.

## Author

**Yunus Cankara**

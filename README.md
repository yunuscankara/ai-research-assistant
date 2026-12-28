# AI Research Assistant

A local Retrieval-Augmented Generation (RAG) assistant that enables users to ask natural-language questions over PDF documents and receive answers with traceable source and page-number attribution.

## Project Overview

**AI Research Assistant** is a RAG-based AI assistant built to answer natural-language questions from indexed PDF documents while showing exact source filenames and page numbers. Rather than relying on unconstrained LLM generation, the current system focuses on extraction quality, bounded Turkish-aware chunking, cosine similarity filtering, unanswerable-query handling, and automated RAG evaluation.

> **Scope Notice:** This repository provides both a local RAG CLI (`main.py`) and a minimal single-user web application (**AI Study Assistant**: FastAPI backend in `app/api/` + Next.js frontend in `frontend/`) for uploading PDFs, selecting a single document or searching across all indexed documents, and asking questions with traceable page citations. **Authentication**, **multi-user isolation**, **OCR for scanned PDFs**, and **study workflows (summaries, quizzes, flashcards)** are **not yet implemented** and are tracked under [Planned Features / Roadmap](#planned-features--roadmap). All embedding, reranking, and LLM models run locally without paid external APIs.

### Demo Document

The current demonstration and benchmark suite use the official publication of the Turkish Personal Data Protection Authority (**Kişisel Verileri Koruma Kurumu – KVKK**):

- **Title:** *Üretken Yapay Zekâ ve Kişisel Verilerin Korunması Rehberi*
- **Publication:** KVKK, Yayın No: 113, Kasım 2025 (64 pages; 63 text-extractable pages, 1 blank page)
- **Official Source:** [https://www.kvkk.gov.tr](https://www.kvkk.gov.tr)

> Note: The KVKK PDF is **not** included in the GitHub repository (`data/*.pdf` is gitignored). Download the official guide from KVKK and place it at `data/sample.pdf` (or pass `--pdf <path>`).

### Current Features

- **Dynamic PDF ingestion (`app/ingestion.py`):** Ingest arbitrary user-provided PDFs via CLI (`--ingest file1.pdf file2.pdf`), isolating per-file errors, detecting byte-for-byte duplicates via SHA-256 (`duplicate`), skipping unchanged files (`skipped`), and updating only changed files (`updated`).
- **PDF validation & extraction (`app/pdf_reader.py`):** Enforces non-empty `.pdf` files, `%PDF-` header checks, encrypted/corrupted checks, and configurable file size/page limits (`RAG_MAX_PDF_SIZE_MB=50`, `RAG_MAX_PDF_PAGES=500`), using PyMuPDF with `pypdf` fallback and explicit empty/failed page warnings.
- **Text & table-aware chunking (`app/chunker.py`):** Bounded Turkish-aware splitting preserving word boundaries, ordinals, Markdown `[TABLO]` structure, and headers across chunks.
- **Batched Hugging Face embeddings (`app/embedding.py`):** L2-normalized 384-dimensional embeddings via `sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`) with bounded batching (`RAG_EMBEDDING_BATCH_SIZE=32`).
- **ChromaDB document-aware storage (`app/vector_store.py`):** Persistent local vector store with stable `doc_id`s, document-specific chunk IDs (`<doc_id>_chunk_<i>`), and lifecycle metadata (`indexed_at`, `last_updated_at`, `file_size_bytes`, `status`, `extraction_warnings`).
- **Document management (`app/document_manager.py`):** List documents (`--list-docs`), inspect document details and warnings (`--doc-info`), safely delete exact documents (`--delete-doc ... --confirm`), conditionally re-index updated PDFs (`--reindex-doc`), and run read-only consistency audits (`--check-docs`).
- **Hybrid Search (BM25 + Dense + RRF):** Pure-Python Turkish-aware Okapi BM25 lexical search combined with ChromaDB Dense Search (top-20 each) via Reciprocal Rank Fusion (`k=60`) while preserving `doc_id` isolation.
- **Cross-Encoder Reranking:** Local multilingual reranking using `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` over the top-15 RRF candidate pool to produce top-5 evidence without external paid APIs.
- **Configurable CLI Retrieval Modes:** Supports `--retrieval-mode dense` (default), `--retrieval-mode hybrid`, and `--retrieval-mode hybrid-rerank`, plus `--doc-id` filtering.
- **Ollama local LLM:** Local inference through the Ollama REST API using `qwen2.5:3b` and a document-independent grounding prompt.
- **Source and page-number attribution:** Tags retrieved context blocks with source filename and page number, separating retrieved evidence from the generated answer.
- **Multi-PDF indexing infrastructure:** Stores document metadata so multiple PDFs can coexist in ChromaDB without overwriting one another.
- **SHA-256 hash duplicate detection:** Skips re-embedding unchanged files and replaces only stale chunks when a document changes.
- **Golden Dataset:** A 20-question KVKK benchmark (`eval/golden_dataset.json`) covering direct, semantic, multi-fact, table/list, and unanswerable queries.
- **Retrieval & Evaluation Suite:** Automated calculation of `Recall@5`, `MRR`, `Hit Rate@5`, and `Precision@5` (`Relevant Chunk Precision@5`), plus Phase 2 answer quality and hallucination metrics.
- **Ollama integration tests:** Automated test suite (`tests/test_ollama_integration.py`) verifying live `qwen2.5:3b` connectivity and end-to-end grounding behavior when Ollama is running.

## Tech Stack

Verified directly against `requirements.txt`, `frontend/package.json`, and source code:

- **Backend:** Python (3.10+), **FastAPI** (`fastapi`, `python-multipart`), **Pydantic**, **Uvicorn**
- **Frontend:** **Next.js** (App Router), **React**, **TypeScript**, **Tailwind CSS**
- **PDF Processing:** **PyMuPDF** (`pymupdf`, with `pypdf` fallback)
- **Vector Store & Embeddings:** **ChromaDB** (`chromadb`), **Hugging Face Sentence Transformers** (`sentence-transformers` — bi-encoder & `CrossEncoder`)
- **LLM & Tests:** **Ollama** (local HTTP API via `requests`), **Qwen2.5:3b** (`qwen2.5:3b`), Python `unittest` + ESLint + `tsc`

## Architecture

```text
ai-research-assistant/
├── app/
│   ├── __init__.py
│   ├── api/               # FastAPI web layer (health, documents, chat, schemas)
│   ├── config.py          # Centralized environment-backed configuration
│   ├── pdf_reader.py      # PDF validation, PyMuPDF text/table extraction + pypdf fallback
│   ├── chunker.py         # Bounded word/sentence/table-aware Turkish chunking
│   ├── embedding.py       # SentenceTransformer loader & batched L2 embeddings
│   ├── vector_store.py    # Persistent multi-doc ChromaDB, hash lookup & filtering
│   ├── ingestion.py       # Dynamic PDF ingestion workflow & batch error isolation
│   ├── document_manager.py # Reusable list/info/delete/reindex/integrity operations
│   ├── hybrid_search.py   # Pure-Python Turkish BM25 + RRF fusion + doc_id filtering
│   ├── reranker.py        # Local Cross-Encoder reranking (mmarco-mMiniLMv2-L12-H384-v1)
│   ├── llm.py             # Document-independent Ollama prompt, health check & inference
│   └── evaluation.py      # Independent Retrieval & Answer Quality evaluation runner
├── frontend/              # Next.js + TypeScript + Tailwind CSS minimal web UI
├── eval/
│   ├── golden_dataset.json
│   └── results/
│       ├── evaluation_report.json
│       ├── hybrid_evaluation_report.json
│       └── reranker_evaluation_report.json
├── tests/
│   ├── test_api.py
│   ├── test_chunker.py
│   ├── test_pdf_reader.py
│   ├── test_vector_store.py
│   ├── test_ingestion.py
│   ├── test_document_management.py
│   ├── test_rag_pipeline.py
│   ├── test_hybrid_search.py
│   ├── test_reranker.py
│   ├── test_evaluation.py
│   └── test_ollama_integration.py
├── data/
│   └── sample.pdf         # Local demo PDF (gitignored)
├── main.py                # CLI entrypoint for indexing and Q&A
├── requirements.txt
└── README.md
```

## Dynamic PDF Ingestion & Validation

`app/ingestion.py` implements the backend ingestion pipeline:

```text
PDF Input -> File Validation -> SHA-256 Hash -> Duplicate/Update Check
          -> Text & Table Extraction -> Chunking -> Batched Embeddings
          -> ChromaDB Persistence -> Structured Per-File Report
```

### Supported PDF Validation & Error Handling

Before extraction and embedding, `validate_pdf_file` and `extract_document_with_report` (`app/pdf_reader.py`) check:
- **Path & File Type:** Rejects empty paths, missing files, directories, and non-`.pdf` extensions.
- **File Integrity:** Rejects 0-byte empty files, files lacking a `%PDF-` header, and malformed binaries (falling back to `pypdf` if PyMuPDF fails to open a valid PDF).
- **Encrypted / Scanned PDFs:** Explicitly rejects password-protected PDFs and PDFs containing zero extractable text (noting OCR is required).
- **Resource Limits (Configurable):** Enforces `RAG_MAX_PDF_SIZE_MB` (default `50` MB, `--max-size-mb`) and `RAG_MAX_PDF_PAGES` (default `500` pages, `--max-pages`) to keep ingestion safe on 8 GB RAM systems.
- **Partial Extraction Diagnostics:** Blank or failed individual pages never fail silently; readable pages are ingested while warnings list skipped/failed page numbers.
- **Batch Resilience & Exit Codes:** Multi-file `--ingest` isolates errors per file—continuing remaining valid PDFs—and exits with status code `1` if any file fails.
- **Prompt Injection Defense:** Control bytes (`\x00`–`\x1f`) are stripped during extraction, and the LLM system prompt instructs the model to treat all retrieved PDF text strictly as untrusted reference data.

### Storage Configuration & Document Metadata

Every indexed chunk persists in ChromaDB (`CHROMA_DB_PATH`, default `./chroma_db`; `CHROMA_COLLECTION_NAME`, default `research_documents`) using ID `<doc_id>_chunk_<chunk_index>` and metadata fields:
- `doc_id`, `document_name` (`source`), `file_hash` (`doc_hash`), `page_number`, `chunk_index`, sanitized `source_path`, `file_size_bytes`, `indexed_at`, `last_updated_at`, `status`, and serialized `extraction_warnings`.
- Legacy collections lacking Phase 5 fields (such as older pre-Phase 5 databases) report missing fields cleanly as `N/A` rather than inventing values.
- **Duplicate & Update Rules:** Re-ingesting an unchanged file skips embedding (`skipped`); ingesting an identical file copy at another path is caught by SHA-256 hash (`duplicate`); modifying a file replaces only its own stale chunks (`updated`) while leaving all other indexed documents intact.

## Document Management System

Implemented cleanly in `app/document_manager.py` (CLI-independent functions ready for future FastAPI integration) and exposed via `main.py`:

- **List Documents (`--list-docs`):** Shows all indexed PDFs with `document_name`, `doc_id`, `page_count`, `chunk_count`, `file_size`, `status`, and `indexed_at` (or an informative empty state).
- **View Document Details (`--doc-info "<DOC_ID>"`):** Displays full hash, page coverage, chunk count, file size, on-disk source availability, timestamps, and retained extraction warnings.
- **Safe Document Deletion (`--delete-doc "<DOC_ID>" --confirm`):** Deletes **only** the exact chunks belonging to `<DOC_ID>` and verifies post-deletion removal (`remaining == 0`). Without `--confirm`, displays the document's details and exits without modifying ChromaDB. Original PDF files on disk and unrelated documents are never touched.
- **Re-index Existing Document (`--reindex-doc "<DOC_ID>"`):** Re-validates the original PDF and checks its SHA-256 hash. Skips embedding if unchanged; if modified, replaces only `<DOC_ID>`'s chunks, preserves original `indexed_at`, updates `last_updated_at`, and reports old vs new chunk counts. If the original PDF is missing, existing ChromaDB records are preserved and a clear error is returned.
- **Read-Only Integrity Audit (`--check-docs`):** Scans ChromaDB read-only for missing/conflicting metadata, orphaned chunks, duplicate chunk indices, duplicate SHA-256 hashes across `doc_id`s, invalid page numbers, and missing source PDFs on disk without modifying any data.

## RAG Pipeline & CLI Usage

1. **Configuration (`app/config.py`):** Centralizes defaults (`EMBEDDING_MODEL_NAME`, `RERANKER_MODEL_NAME`, `OLLAMA_URL`, `OLLAMA_MODEL`, `OLLAMA_TEMPERATURE=0.1`, `CHROMA_DB_PATH`, `RAG_CHUNK_SIZE=800`, `RAG_CHUNK_OVERLAP=100`, `RAG_EMBEDDING_BATCH_SIZE=32`, `RAG_MAX_PDF_SIZE_MB=50`, `RAG_MAX_PDF_PAGES=500`, `RAG_TOP_K=5`, `RAG_MAX_DISTANCE=0.50`, `RAG_RETRIEVAL_MODE=dense`, `RAG_HYBRID_CANDIDATE_K=20`, `RAG_RRF_K=60`, `RAG_RERANK_CANDIDATE_K=15`, `RAG_RERANK_BATCH_SIZE=8`).
2. **Retrieval Modes (`app/vector_store.py`, `app/hybrid_search.py`, `app/reranker.py`):**
   - `dense` *(default)*: Queries ChromaDB cosine similarity top-`K` candidates and filters by `max_distance`. If zero chunks pass the threshold, `run_rag_query` returns an insufficient-evidence message **without calling the LLM**.
   - `hybrid`: Combines top-20 **Dense Search** candidates with top-20 pure-Python Turkish **BM25** candidates using **Reciprocal Rank Fusion** (`RRF_score(d) = Σ 1 / (60 + rank(d))`), scoped identically by `--doc-id` / `where` filters.
   - `hybrid-rerank`: Forwards the top-15 RRF candidate pool to the local multilingual Cross-Encoder (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) and selects the top-5 chunks before applying threshold filtering. Raises `RerankerLoadError` explicitly if the model cannot load (no silent fallback).
3. **Context Formatting & Answer Generation (`main.py`, `app/llm.py`):** Every retrieved chunk is labeled `[Kanıt i | Kaynak: <file> | Sayfa: <page>]`. Post-processing (`extract_traceable_citations`) lists only citations matching both the answer and retrieved evidence, clearly identifying which document and page each citation came from.

### CLI Examples (Ingestion & Document-Aware Querying)

```bash
source .venv/bin/activate

# Ingest a single PDF
python main.py --ingest ./my_documents/lecture_notes.pdf

# Ingest multiple PDFs independently
python main.py --ingest ./my_documents/lecture_notes.pdf ./my_documents/book.pdf

# List all indexed documents and their doc_ids
python main.py --list-docs

# View full details and retained warnings for a specific document
python main.py --doc-info "<DOC_ID>"

# Run a read-only integrity check across all ChromaDB records
python main.py --check-docs

# Re-index an existing document (skips if unchanged; updates only that document if modified)
python main.py --reindex-doc "<DOC_ID>"

# Preview deletion safely without --confirm, then confirm exact document removal
python main.py --delete-doc "<DOC_ID>"
python main.py --delete-doc "<DOC_ID>" --confirm

# Query across all indexed documents
python main.py -q "Explain the main concepts."

# Query a specific document using its doc_id
python main.py --doc-id "<DOC_ID>" -q "Explain the main concepts."

# Query with explicit retrieval modes against an isolated DB path
python main.py --db-path chroma_db_kvkk --retrieval-mode dense -q "6698 sayılı Kanunun 3. maddesine göre kişisel veri nasıl tanımlanmaktadır?"
python main.py --db-path chroma_db_kvkk --retrieval-mode hybrid -q "6698 sayılı Kanunun 10. maddesinde düzenlenen aydınlatma yükümlülüğü kapsamında hangi konularda bilgi verilmesi zorunludur?"
python main.py --db-path chroma_db_kvkk --retrieval-mode hybrid-rerank -q "Tablo 2'de metin üreten YZ ile görsel üreten YZ kategorilerinde hangi başlıca yöntemler listelenmektedir?"
```

### Example Terminal Output (Observed Ingestion Run)

```text
Opening ChromaDB at './chroma_db'...
Loading embedding model...
Empty/unextractable pages in 'sample.pdf': [63]

==================================================
INGESTION SUMMARY
==================================================
- [INDEXED] sample.pdf | doc_id=4c2e01110ad4bfda | pages=63/64 | chunks=299
    Warning: Skipped empty pages without extractable text: [63]
Totals -> indexed=1, updated=0, skipped=0, duplicate=0, empty=0, failed=0
==================================================

==================================================
INDEXED DOCUMENTS
==================================================
- sample.pdf | doc_id=4c2e01110ad4bfda | pages=63 | chunks=299 | hash=8738c491ba99...
==================================================
Total chunks in collection: 299
```

## Golden Dataset

`eval/golden_dataset.json` (`ai_research_assistant_kvkk_golden_v1`) contains **20 curated questions** grounded directly in the KVKK guide (`data/sample.pdf`):
- **Direct factual (`direct`, 5):** Single-fact definitions and rules (6698 Law Art. 3 personal data, controller vs processor, hallucination/black box glossary, adequacy decision review period & regulation date, Art. 10 disclosure duties).
- **Semantic (`semantic`, 5):** Paraphrased queries (personal data generation at output stage without PII in prompt, limits of public social media scraping under publicization, retention limits for training chats, Art. 11(1)(g) objection right, user privacy precautions).
- **Multi-fact (`multi_fact`, 4):** Cross-section/multi-page synthesis (5 lifecycle stages + training data collection methods, Art. 5 hierarchy & Art. 6 special-category restrictions, GenAI attack controls & red teaming, parental safeguards against deep fakes).
- **Table/List (`table`, 3):** Structured comparisons and legal principle lists (Table 1: Conventional AI vs GenAI, Table 2: text vs visual GenAI methods, Art. 4 general principles list).
- **Unanswerable (`unanswerable_missing` & `unanswerable_insufficient`, 3):** Out-of-document traps not present in the guide (2026 administrative fine TL brackets, GPT-5/Claude 4 parameter counts & API pricing, KVKK 2025 budget & staff headcount).

## Evaluation Metrics

Implemented in `app/evaluation.py`, evaluating **Retrieval** independently of **Answer Quality**:

### Retrieval Metrics (LLM-Independent)
- **`Recall@K`:** Fraction of a question's `relevant_evidence` phrases found inside top-`K` chunks matching `expected_source` and `expected_pages`, macro-averaged across answerable questions.
- **`MRR` (Mean Reciprocal Rank):** Mean of `1 / rank` of the first relevant chunk within top-`K`.
- **`Hit Rate@K`:** Fraction of answerable questions retrieving at least one relevant chunk in top-`K`.
- **`Relevant Chunk Precision@K`:** Mean fraction of top-`K` retrieved chunks that are relevant for answerable questions.
- **Post-Threshold Usable Evidence:** Tracks how many of top-`K` candidates pass `max_distance` (`Avg Usable Evidence` for answerable vs unanswerable queries).

### Answer Quality & Hallucination Metrics
- **`Answerable Success Rate`:** Fraction of answerable questions receiving a non-abstaining answer covering at least 60% of `expected_answer_facts` AND passing groundedness support.
- **`Unanswerable Rejection Rate`:** Fraction of unanswerable questions properly rejected—either pre-LLM via similarity threshold (`Pre-LLM Threshold Rejection`) or by explicit LLM abstention.
- **`Answer Support / Groundedness`:** Heuristic lexical stem-prefix and numeric verification comparing the generated answer against retrieved context blocks (`support_score >= 0.65` and zero unsupported numbers).
- **`Citation Correctness`:** Verifies that citations trace back to retrieved evidence without fabricated pages and match `expected_source` / `expected_pages`.

## Running Evaluation

Evaluation runs against an isolated temporary ChromaDB so it never modifies `chroma_db/` or `chroma_db_kvkk/`:

```bash
# Retrieval-only evaluation across modes (fast, deterministic, no Ollama needed)
python -m app.evaluation --retrieval-mode dense
python -m app.evaluation --retrieval-mode hybrid --output eval/results/hybrid_evaluation_report.json
python -m app.evaluation --retrieval-mode hybrid-rerank --rerank-candidates 15 --output eval/results/reranker_evaluation_report.json

# Full evaluation including live Ollama (qwen2.5:3b) answer generation
python -m app.evaluation --run-llm

# Custom threshold or top-k
python -m app.evaluation --top-k 5 --max-distance 0.50 --output eval/results/evaluation_report.json
```

### Measured Benchmark Results (KVKK Test Set)

> **Scope Note:** All metrics below were measured on the **20-question KVKK Golden Dataset** (`eval/golden_dataset.json`, 299 indexed chunks, `K=5`, `max_distance=0.50`). Phase 3 (`hybrid` and `hybrid-rerank`) benchmarks were run in **`retrieval_only` mode** (`eval/results/hybrid_evaluation_report.json` and `eval/results/reranker_evaluation_report.json`). **A full 20-question LLM answer-quality evaluation has not yet been completed for Hybrid or Hybrid + Reranker**; answer-quality numbers below belong strictly to the Phase 2 Dense baseline (`evaluation_report.json`).

#### Retrieval Comparison (20-Question KVKK Dataset, `retrieval_only` comparison)

| Metric | Dense | Hybrid | Hybrid + Reranker |
|---|---:|---:|---:|
| Recall@5 | 0.6078 | 0.7255 | 0.7843 |
| MRR | 0.5529 | 0.6294 | 0.8500 |
| Hit Rate@5 | 0.8235 | 0.8824 | 1.0000 |
| Precision@5 | 0.1882 | 0.2471 | 0.2706 |

- **Reranker model:** `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (pool `K=15`, `batch_size=8`, local inference).

#### Phase 2 Dense Baseline Answer Quality & Rejection (`qwen2.5:3b`, `eval/results/evaluation_report.json`)

- **Answer Quality (`qwen2.5:3b`, Dense):**
  - `Answerable Success Rate`: `0.6471`
  - `Fact Coverage`: `0.5863`
  - `Answer Support`: `0.8476`
  - `Supported Answer Rate`: `0.8824`
  - `Citation Correctness`: `0.8235`
- **Hallucination & Rejection (`qwen2.5:3b`, Dense):**
  - `Unanswerable Rejection Rate`: `0.6667` (`Pre-LLM Threshold Rejection`: `0.0000`)
  - `Unsupported numerical claims`: `0`

## Web Application (Local FastAPI + Next.js)

Run the local **AI Study Assistant** web interface (`http://localhost:3000`) backed by the FastAPI server (`http://localhost:8000`) using `hybrid-rerank` retrieval internally.

### Prerequisites

1. Create/activate the Python environment and install backend dependencies:
   ```bash
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Ensure Ollama is running with the configured model:
   ```bash
   ollama pull qwen2.5:3b
   ollama serve
   ```
3. Install frontend dependencies once:
   ```bash
   cd frontend
   npm install
   cd ..
   ```

### 1. Start the FastAPI Backend

```bash
.venv/bin/uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

- Embedding (`paraphrase-multilingual-MiniLM-L12-v2`) and Cross-Encoder reranker (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) models are loaded **once** during FastAPI lifespan startup.
- Uploaded PDFs are saved under `RAG_UPLOAD_DIR` (default `./data/uploads`, gitignored) and indexed into `CHROMA_DB_PATH` (default `./chroma_db`).
- Available API endpoints:
  - `GET /api/health`
  - `POST /api/documents/upload`
  - `GET /api/documents`
  - `GET /api/documents/{doc_id}`
  - `DELETE /api/documents/{doc_id}`
  - `POST /api/documents/{doc_id}/summary`
  - `POST /api/chat`

### 2. Start the Next.js Frontend

In a second terminal:

```bash
cd frontend
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). To point the frontend at a different backend URL, set `NEXT_PUBLIC_API_BASE_URL` (defaults to `http://localhost:8000`).

Frontend verification commands:

```bash
cd frontend
npx tsc --noEmit
npm run lint
npm run build
```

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
4. Verify live integration:
   ```bash
   python -m unittest tests/test_ollama_integration.py -v
   ```
   *(If Ollama is not running, live Ollama tests are automatically skipped.)*

## Phase 7 – PDF Summarization & Document Intelligence

AI Study Assistant supports full-document structured PDF summarization independently from the top-k RAG question-answering pipeline:

- **Chat & Summary Tabs:** Selecting a PDF in the sidebar reveals **Chat** and **Summary** tabs in the main workspace. When no document is selected, the all-documents Chat view remains active without exposing document-specific summarization.
- **Summary Workflow:** In the **Summary** tab, click **Generate Summary** to analyze the entire source PDF, view staged progress messages, inspect structured sections with verified source page badges (`Page N`), or click **Regenerate Summary**.
- **Supported Languages:** Automatically detects Turkish or English from the extracted PDF text and generates the summary in the document's original language without auto-translating.
- **Map-Reduce Architecture (`app/summarization/`):**
  1. `extractor.py`: Resolves the stored source PDF path and reuses `extract_document_with_report` to extract ordered pages and tables.
  2. `chunker.py`: Groups pages into context-sized sections (`SummarySectionChunk`) preserving `[Page N]` markers and sentence boundaries, independent of ChromaDB top-5 retrieval.
  3. `prompts.py` & `summarizer.py`: Runs sequential Map summarization over each section using local Ollama (`qwen2.5:3b`) to respect 8 GB RAM limits, treating PDF text strictly as untrusted data, followed by sequential hierarchical Reduce.
  4. **Chunk-Scoped Citation Verification:** Each final section and concept's `source_pages` is validated strictly against the actual chunk pages it was derived from; unverified or hallucinated page numbers are omitted.
- **API Endpoint:** `POST /api/documents/{doc_id}/summary` returns `document_id`, `document_name`, `language`, and `summary` (`overview`, `main_topics`, `sections`, `important_concepts`, `key_findings`, `conclusion`).

## Running Tests

Run the full automated test suite (uses temporary files and temporary ChromaDB directories):

```bash
python -m unittest discover -s tests -v
```

Latest verified suite result: **81/81 tests passed, 0 failed, 0 skipped. Live Ollama qwen2.5:3b integration (RAG + Summarization) included.** *(When Ollama is unavailable, live integration tests are skipped automatically and all unit/API tests run with mocks.)*

## Known Limitations

- **Hybrid & Reranker LLM evaluation pending:** Phase 3/4 retrieval modes (`hybrid` and `hybrid-rerank`) have been benchmarked on all 20 KVKK questions in `retrieval_only` mode; a full 20-question LLM answer-quality evaluation (`full_ollama`) on those modes has not yet been completed.
- **Unanswerable domain-adjacent queries pass cosine threshold:** On the 64-page KVKK guide, recurring legal terminology keeps cosine distances below `0.50` even for out-of-scope KVKK trap queries (`q18–q20`), leaving rejection dependent on LLM abstention rather than pre-LLM distance thresholding.
- **Cross-Encoder CPU latency:** Reranking 15 candidates with `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (`batch_size=8`) adds ~`330–500 ms` per query on CPU (~`1.05–1.5 s` cold local cache load, ~`145–170 MB` additional RSS).
- **Borderless visual tables:** Tables without vector grid lines (such as *Tablo 1* and *Tablo 2* in the KVKK guide) are extracted as ordered text blocks rather than `[TABLO]` Markdown grids by PyMuPDF `find_tables()`.
- **No OCR for scanned PDFs:** Image-only PDFs without an extractable text layer raise a `ValueError` (blank page `[63]` in the KVKK guide is safely skipped and reported).
- **Heuristic evaluation limits:** Automated `Recall@K` uses normalized substring matching against Golden Dataset evidence snippets, `Answer Support` uses lexical/numeric overlap rather than semantic NLI/human judging.
- **Manual cleanup on re-indexed `doc_id` changes:** Modifying a PDF updates its SHA-256 hash and therefore produces a new `doc_id` while safely removing old chunks; `--check-docs` flags missing original PDF paths as warnings without auto-deleting indexed records.
- **Single-user local MVP:** Authentication, multi-user document isolation, and user management are not implemented in the current web application.
- **Synchronous summarization & no summary persistence:** `POST /api/documents/{doc_id}/summary` runs as a single synchronous HTTP request (with a 300,000 ms frontend timeout) and sequential Map-Reduce on `qwen2.5:3b`; summaries are kept in client memory during the session and are not persisted to a database.

## Planned Features / Roadmap

> The items below are **planned future improvements and are not yet implemented** in the current codebase:

- **Full Phase 3/4 LLM Evaluation:** Complete 20-question `full_ollama` answer-quality benchmarking for `hybrid` and `hybrid-rerank` modes.
- **OCR Support:** Add optional OCR fallback for scanned image-only PDFs.
- **Authentication & Multi-user Document Isolation:** User accounts and isolated per-user workspaces/collections.
- **AI Study Assistant Features:** Add document summaries, quizzes, and flashcards generation workflows.

## Author

**Yunus Cankara**

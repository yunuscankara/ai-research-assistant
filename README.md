# AI Research Assistant

A local Retrieval-Augmented Generation (RAG) assistant that enables users to ask natural-language questions over PDF documents and receive answers with traceable source and page-number attribution.

## Project Overview

**AI Research Assistant** is a RAG-based AI assistant built to answer natural-language questions from indexed PDF documents while showing exact source filenames and page numbers. Rather than relying on unconstrained LLM generation, the current system focuses on extraction quality, bounded Turkish-aware chunking, cosine similarity filtering, unanswerable-query handling, and automated RAG evaluation.

> **Scope Notice:** This repository currently provides a local CLI workflow over local PDF paths (`data/sample.pdf` or `--pdf <path>`). **Dynamic PDF upload** and a **multi-user web interface** are **not yet implemented** and are tracked under [Planned Features / Roadmap](#planned-features--roadmap).

### Demo Document

The current demonstration and benchmark suite use the official publication of the Turkish Personal Data Protection Authority (**Kişisel Verileri Koruma Kurumu – KVKK**):

- **Title:** *Üretken Yapay Zekâ ve Kişisel Verilerin Korunması Rehberi*
- **Publication:** KVKK, Yayın No: 113, Kasım 2025 (64 pages; 63 text-extractable pages, 1 blank page)
- **Official Source:** [https://www.kvkk.gov.tr](https://www.kvkk.gov.tr)

> Note: The KVKK PDF is **not** included in the GitHub repository (`data/*.pdf` is gitignored). Download the official guide from KVKK and place it at `data/sample.pdf` (or pass `--pdf <path>`).

### Current Features

- **PDF text extraction:** PyMuPDF (`pymupdf`) extraction of ordered text blocks and structured tables, with automatic `pypdf` fallback and blank/failed page reporting.
- **Text chunking:** Bounded Turkish-aware splitting that respects word boundaries, sentence endings, and ordinals (`1.`, `53.`).
- **Table-aware chunking:** Preserves Markdown `[TABLO]` structure and repeats table headers when oversized tables span multiple chunks.
- **Hugging Face embeddings:** L2-normalized 384-dimensional embeddings via `sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`).
- **ChromaDB vector search:** Persistent local vector storage with cosine similarity search and configurable distance thresholding (`RAG_MAX_DISTANCE`).
- **Ollama local LLM:** Local inference through the Ollama REST API using `qwen2.5:3b` and a document-independent grounding prompt.
- **Source and page-number attribution:** Tags retrieved context blocks with source filename and page number, separating retrieved evidence from the generated answer.
- **Multi-PDF indexing infrastructure:** Stores document metadata so multiple PDFs can coexist in ChromaDB without overwriting one another.
- **SHA-256 hash duplicate detection:** Skips re-embedding unchanged files and replaces only stale chunks when a document changes.
- **Golden Dataset:** A 20-question KVKK benchmark (`eval/golden_dataset.json`) covering direct, semantic, multi-fact, table/list, and unanswerable queries.
- **Retrieval evaluation:** Automated, LLM-independent calculation of `Recall@5`, `MRR`, `Hit Rate@5`, and `Precision@5` (`Relevant Chunk Precision@5`), alongside answer quality and hallucination metrics.
- **Ollama integration tests:** Automated test suite (`tests/test_ollama_integration.py`) verifying live `qwen2.5:3b` connectivity and end-to-end grounding behavior when Ollama is running.

## Tech Stack

Verified directly against `requirements.txt` and source code:

- **Python** (3.10+)
- **PyMuPDF** (`pymupdf`, with `pypdf` fallback)
- **ChromaDB** (`chromadb`)
- **Hugging Face Sentence Transformers** (`sentence-transformers`)
- **Ollama** (local HTTP API via `requests`)
- **Qwen2.5:3b** (`qwen2.5:3b`)
- **unittest** (Python standard library test framework)

## Architecture

```text
ai-research-assistant/
├── app/
│   ├── __init__.py
│   ├── config.py          # Centralized environment-backed configuration
│   ├── pdf_reader.py      # PyMuPDF text & Markdown table extraction + pypdf fallback
│   ├── chunker.py         # Bounded word/sentence/table-aware Turkish chunking
│   ├── embedding.py       # SentenceTransformer loader & L2-normalized embeddings
│   ├── vector_store.py    # Persistent multi-doc ChromaDB + cosine distance filtering
│   ├── llm.py             # Document-independent Ollama prompt, health check & inference
│   └── evaluation.py      # Independent Retrieval & Answer Quality evaluation runner
├── eval/
│   ├── golden_dataset.json
│   └── results/
│       └── evaluation_report.json
├── tests/
│   ├── test_chunker.py
│   ├── test_pdf_reader.py
│   ├── test_vector_store.py
│   ├── test_rag_pipeline.py
│   ├── test_evaluation.py
│   └── test_ollama_integration.py
├── data/
│   └── sample.pdf         # Local demo PDF (gitignored)
├── main.py                # CLI entrypoint for indexing and Q&A
├── requirements.txt
└── README.md
```

## PDF Processing

Document ingestion in `app/pdf_reader.py` prioritizes **PyMuPDF** (`extract_document_with_report` / `extract_pages_from_pdf`):
- Detects bordered tables using `page.find_tables()`, resolves vertically merged cell bounding boxes (`(birleşik hücre)`), merges split-border micro-rows, and formats tables as Markdown under a `[TABLO]` header.
- Filters raw text blocks overlapping table bounding boxes so table content is not duplicated as unstructured text, preserving natural vertical reading order.
- Preserves `page_number` (1-indexed), `source`, `tables_count`, and extraction method metadata.
- Reports `empty_pages` (e.g., blank page `[63]` in the KVKK guide) and `failed_pages`; raises explicit errors on missing, encrypted, corrupted, or image-only (OCR-needed) PDFs.
- Falls back automatically to `pypdf` (`_extract_with_pypdf`) if PyMuPDF fails to open or extract a document.

## RAG Pipeline & Indexing

1. **Configuration (`app/config.py`):** Centralizes defaults (`EMBEDDING_MODEL_NAME`, `OLLAMA_URL`, `OLLAMA_MODEL`, `CHROMA_DB_PATH`, `RAG_CHUNK_SIZE=800`, `RAG_CHUNK_OVERLAP=100`, `RAG_TOP_K=5`, `RAG_MAX_DISTANCE=0.50`).
2. **Isolated Indexing (`index_document` in `main.py`):** Computes a SHA-256 hash (`compute_file_hash`). If `(source, doc_hash)` is already stored in ChromaDB, indexing and embedding are skipped. Updated files replace only their own stale chunks.
3. **Embedding (`app/embedding.py`):** Uses `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions, L2-normalized), preferring local HuggingFace cache when offline.
4. **Retrieval & Thresholding (`app/vector_store.py`):** Queries top-`K` candidates using cosine distance, then filters by `max_distance`. If zero chunks pass the threshold, `run_rag_query` returns an insufficient-evidence message **without calling the LLM**.
5. **Context Formatting & Answer Generation (`main.py`, `app/llm.py`):** Every retrieved chunk is labeled `[Kanıt i | Kaynak: <file> | Sayfa: <page>]`. A general-purpose system prompt instructs `qwen2.5:3b` to answer strictly from context, cite exact source/page headers, and refuse unsupported claims. Post-processing (`extract_traceable_citations`) lists only citations actually appearing in both the answer and retrieved evidence, keeping retrieved evidence visually separate from generated output.

### Indexing & Querying Commands

```bash
source .venv/bin/activate

# Index the KVKK PDF into an isolated ChromaDB path and ask a question interactively
python main.py --db-path chroma_db_kvkk --pdf data/sample.pdf

# Query the isolated KVKK index without re-indexing
python main.py --skip-index --db-path chroma_db_kvkk -q "6698 sayılı Kanunun 3. maddesine göre kişisel veri nasıl tanımlanmaktadır?"

# Custom similarity threshold
python main.py --skip-index --db-path chroma_db_kvkk --max-distance 0.50 -q "Veri sorumlusu ile veri işleyen kimdir?"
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
# Retrieval-only evaluation (fast, deterministic, no Ollama needed)
python -m app.evaluation

# Full evaluation including live Ollama (qwen2.5:3b) answer generation
python -m app.evaluation --run-llm

# Custom threshold or top-k
python -m app.evaluation --top-k 5 --max-distance 0.50 --output eval/results/evaluation_report.json
```

### Measured Benchmark Results (KVKK Test Set)

> **Scope Note:** The metrics below reflect observed measurements on the current 20-question KVKK test set (`eval/golden_dataset.json`, 299 indexed chunks, `K=5`, `max_distance=0.50`, live `qwen2.5:3b` via Ollama), recorded in `eval/results/evaluation_report.json`. They represent benchmark results for this specific test set and configuration, not general performance guarantees across arbitrary documents.

- **Retrieval:**
  - `Recall@5`: `0.6078`
  - `MRR`: `0.5529`
  - `Hit Rate@5`: `0.8235`
  - `Precision@5` (`Relevant Chunk Precision@5`): `0.1882`
  - `Avg Usable Evidence (Answerable)`: `4.5882` | `(Unanswerable)`: `2.6667`
- **Answer Quality (`qwen2.5:3b`):**
  - `Answerable Success Rate`: `0.6471`
  - `Fact Coverage`: `0.5863`
  - `Answer Support`: `0.8476`
  - `Supported Answer Rate`: `0.8824`
  - `Citation Correctness`: `0.8235`
- **Hallucination & Rejection:**
  - `Unanswerable Rejection Rate`: `0.6667` (`Pre-LLM Threshold Rejection`: `0.0000`)
  - `Unsupported numerical claims`: `0`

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

## Running Tests

Run the full automated test suite (uses temporary files and temporary ChromaDB directories):

```bash
python -m unittest discover -s tests -v
```

Latest verified suite result: **`33/33 passed` (live Ollama integration included)**. *(When Ollama is unavailable, the live integration test is skipped automatically and the remaining 32 unit tests run.)*

## Known Limitations

- **Dense-only retrieval on long multi-topic legal documents:** In the 64-page KVKK guide (299 chunks), recurring legal concepts (e.g., *aydınlatma yükümlülüğü*, *halüsinasyon*, *6698 sayılı Kanun*) appear across multiple chapters, pulling dense cosine distances below `0.50` even for out-of-scope KVKK questions (`Pre-LLM Threshold Rejection = 0.0` on domain-adjacent unanswerable queries) and occasionally ranking summary pages ahead of exact definition/list sections. Hybrid search (BM25 + dense) and reranking are needed for higher precision.
- **Borderless visual tables:** Tables without vector grid lines (such as *Tablo 1* and *Tablo 2* in the KVKK guide) are extracted as ordered text blocks rather than `[TABLO]` Markdown grids by PyMuPDF `find_tables()`.
- **No OCR for scanned PDFs:** Image-only PDFs without an extractable text layer raise a `ValueError` (blank page `[63]` in the KVKK guide is safely skipped and reported).
- **Heuristic evaluation limits:** Automated `Recall@K` uses normalized substring matching against Golden Dataset evidence snippets, `Answer Support` uses lexical/numeric overlap rather than semantic NLI/human judging, and `is_abstention_answer()` may misclassify answers containing both domain negations and partial-missing disclaimers.
- **Terminal-only interface:** No dynamic PDF upload, multi-user isolation, or web interface is implemented yet.

## Planned Features / Roadmap

> The items below are **planned future improvements and are not yet implemented** in the current codebase:

- **Hybrid Search (BM25 + Dense Search):** Combine lexical keyword matching with dense vector retrieval (e.g., via Reciprocal Rank Fusion) to improve exact-term ranking on legal/technical queries.
- **Cross-Encoder Reranking:** Rerank top retrieved candidates before LLM generation to raise `MRR` and `Precision@K`.
- **Dynamic PDF Upload:** Allow users to upload new PDF documents dynamically at runtime rather than relying solely on local CLI arguments.
- **Multi-user document isolation:** Separate indexed collections and user sessions per user/workspace.
- **Web-based chat interface:** Provide a browser-based conversational UI alongside source previews.
- **AI study assistant features:** Add document summaries, quizzes, and flashcards generation workflows.

## Author

**Yunus Cankara**

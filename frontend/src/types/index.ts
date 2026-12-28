export interface HealthResponse {
  status: string;
  api_available: boolean;
  ollama_available: boolean;
  model_name: string;
  model_available: boolean;
  vector_db_available: boolean;
  embedding_loaded: boolean;
  reranker_loaded: boolean;
  reranker_error?: string | null;
}

export interface DocumentSummary {
  document_id: string;
  document_name: string;
  page_count: number;
  chunk_count: number;
  file_size_bytes: number | null;
  indexed_at: string | null;
  last_updated_at: string | null;
  status: string;
}

export interface DocumentListResponse {
  documents: DocumentSummary[];
  total: number;
}

export interface DocumentUploadResponse {
  document_id: string;
  document_name: string;
  status: "indexed" | "updated" | "skipped" | "duplicate" | string;
  page_count: number;
  chunk_count: number;
  duplicate_of: string | null;
  warnings: string[];
  message: string;
}

export interface DocumentDeleteResponse {
  deleted: boolean;
  status: string;
  document_id: string;
  document_name: string | null;
  chunks_deleted: number;
  message: string;
}

export interface ChatSource {
  document_id: string;
  document_name: string;
  page_number: number;
  chunk_id: string;
}

export interface ChatRequest {
  message: string;
  doc_id?: string | null;
}

export interface ChatResponse {
  answer: string;
  answered: boolean;
  sources: ChatSource[];
  doc_id: string | null;
}

export interface ChatMessageItem {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources: ChatSource[];
  answered?: boolean;
  isError?: boolean;
  scopeLabel?: string;
}

export interface UploadNotice {
  type: "success" | "info" | "error";
  text: string;
}

export interface SummarySectionItem {
  title: string;
  content: string;
  source_pages: number[];
}

export interface SummaryConceptItem {
  term: string;
  definition: string;
  source_pages: number[];
}

export interface StructuredSummary {
  overview: string;
  main_topics: string[];
  sections: SummarySectionItem[];
  important_concepts: SummaryConceptItem[];
  key_findings: string[];
  conclusion: string;
}

export interface DocumentSummaryResponse {
  document_id: string;
  document_name: string;
  language: string;
  summary: StructuredSummary;
}

export type WorkspaceTab = "chat" | "summary";

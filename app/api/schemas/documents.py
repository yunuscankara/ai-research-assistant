from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Service health status without exposing local filesystem paths or environment details."""

    status: str
    api_available: bool
    ollama_available: bool
    model_name: str
    model_available: bool
    vector_db_available: bool
    embedding_loaded: bool
    reranker_loaded: bool
    reranker_error: str | None = None


class DocumentSummary(BaseModel):
    """Lightweight representation of an indexed PDF document for sidebar listing."""

    document_id: str
    document_name: str
    page_count: int
    chunk_count: int
    file_size_bytes: int | None = None
    indexed_at: str | None = None
    last_updated_at: str | None = None
    status: str


class DocumentListResponse(BaseModel):
    """Response payload for GET /api/documents."""

    documents: list[DocumentSummary]
    total: int


class DocumentDetailResponse(BaseModel):
    """Detailed metadata response for GET /api/documents/{doc_id}."""

    document_id: str
    document_name: str
    file_hash: str
    page_count: int
    extracted_page_count: int
    chunk_count: int
    file_size_bytes: int | None = None
    indexed_at: str | None = None
    last_updated_at: str | None = None
    status: str
    source_available: bool
    extraction_warnings: list[str] = Field(default_factory=list)


class DocumentUploadResponse(BaseModel):
    """Result payload for POST /api/documents/upload."""

    document_id: str
    document_name: str
    status: str
    page_count: int
    chunk_count: int
    duplicate_of: str | None = None
    warnings: list[str] = Field(default_factory=list)
    message: str


class DocumentDeleteResponse(BaseModel):
    """Result payload for DELETE /api/documents/{doc_id}."""

    deleted: bool
    status: str
    document_id: str
    document_name: str | None = None
    chunks_deleted: int
    message: str

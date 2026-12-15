from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    """Request payload for POST /api/chat."""

    message: str = Field(..., min_length=1, max_length=4000)
    doc_id: str | None = Field(default=None)

    @field_validator("message")
    @classmethod
    def validate_non_blank_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty or whitespace only.")
        return cleaned

    @field_validator("doc_id")
    @classmethod
    def normalize_doc_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ChatSource(BaseModel):
    """Verified citation traceable directly to retrieved evidence."""

    document_id: str
    document_name: str
    page_number: int
    chunk_id: str


class ChatResponse(BaseModel):
    """Response payload for POST /api/chat."""

    answer: str
    answered: bool
    sources: list[ChatSource] = Field(default_factory=list)
    doc_id: str | None = None

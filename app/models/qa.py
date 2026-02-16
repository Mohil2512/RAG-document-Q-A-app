"""Request and response models for documents and question answering."""

from typing import Literal

from pydantic import BaseModel, Field


class ConversationTurn(BaseModel):
    """One user or assistant message used to resolve a follow-up question."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4_000)


class AskRequest(BaseModel):
    """Question submitted against the uploaded document collection."""

    question: str = Field(min_length=1, max_length=10_000)
    history: list[ConversationTurn] = Field(default_factory=list, max_length=6)


class AnswerSource(BaseModel):
    """Source passage used to ground an answer."""

    document: str
    page: int
    snippet: str
    score: float


class AskResponse(BaseModel):
    """Grounded answer and its supporting source passages."""

    answer: str
    sources: list[AnswerSource]


class DocumentResponse(BaseModel):
    """Public metadata for an uploaded document."""

    id: str
    name: str
    uploaded_at: str


class DocumentUploadResponse(DocumentResponse):
    """Document metadata plus the number of indexed text chunks."""

    chunks: int
from datetime import date, time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, min_length=1, max_length=100)

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message cannot be empty or whitespace.")
        return value.strip()


class SourceInfo(BaseModel):
    document_id: str
    filename: str | None = None
    page: int | None = None
    chunk_index: int | None = None
    score: float


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[SourceInfo] = Field(default_factory=list)
    booking_status: str | None = None
    booking: dict[str, Any] | None = None


class UploadItemResult(BaseModel):
    document_id: str | None = None
    filename: str
    chunk_count: int = 0
    storage_status: str
    error: str | None = None


class UploadResponse(BaseModel):
    documents: list[UploadItemResult]
    status: str


class BookingConfirmRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)


class BookingResponse(BaseModel):
    booking_id: str
    candidate_name: str
    candidate_email: str
    interview_date: date
    interview_time: time
    status: str

    model_config = ConfigDict(from_attributes=True)

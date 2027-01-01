from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """
    Validate incoming chat requests.
    """

    query: str = Field(
        min_length=1,
        max_length=4000
    )

    session_id: str | None = Field(
        default=None,
        max_length=100
    )

    document_id: str | None = None

    top_k: int = Field(
        default=5,
        ge=1,
        le=20
    )

    image_top_k: int = Field(
        default=3,
        ge=0,
        le=5
    )


class CitationResponse(BaseModel):

    id: str

    chunk_id: str

    source: str | None = None

    page: int | None = None

    modality: Literal["text", "image"]

    content_type: str | None = None

    content: str

    image_url: str | None = None


class ChatResponse(BaseModel):

    session_id: str

    query: str

    answer: str

    citations: list[CitationResponse]

    invalid_citations: list[str]

    duration_seconds: float
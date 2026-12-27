import math

from dataclasses import dataclass
from copy import deepcopy
from typing import Any

from src.embeddings.embedding_record import Modality


@dataclass
class SearchResult:
    """
    Represent a retrieved document chunk along with
    its similarity score and associated metadata.

    Independent of the underlying vector database.
    """

    chunk_id: str

    score: float

    content: str

    metadata: dict[str, Any]

    modality: Modality

    model_name: str

    def __post_init__(self) -> None:
        """
        Validate and standardize the search result.
        """

        # Validate chunk identity.
        if not isinstance(self.chunk_id, str):
            raise TypeError(
                "Chunk ID must be a string"
            )

        if not self.chunk_id.strip():
            raise ValueError(
                "Chunk ID cannot be empty"
            )

        # Validate similarity score.
        if isinstance(self.score, bool):
            raise TypeError(
                "Score must be numeric"
            )

        try:
            self.score = float(self.score)

        except (TypeError, ValueError) as exc:
            raise TypeError(
                "Score must be numeric"
            ) from exc

        if not math.isfinite(self.score):
            raise ValueError(
                "Score must be finite"
            )

        # Validate document content.
        if not isinstance(self.content, str):
            raise TypeError(
                "Content must be a string"
            )

        # Validate metadata.
        if not isinstance(self.metadata, dict):
            raise TypeError(
                "Metadata must be a dictionary"
            )

        # Prevent accidental modification of
        # the original metadata.
        self.metadata = deepcopy(self.metadata)

        # Validate modality.
        if self.modality not in {"text", "image"}:
            raise ValueError(
                f"Unsupported modality: {self.modality}"
            )

        # Validate embedding model identity.
        if not isinstance(self.model_name, str):
            raise TypeError(
                "Model name must be a string"
            )

        if not self.model_name.strip():
            raise ValueError(
                "Model name cannot be empty"
            )

        # Verify metadata identity when available.
        metadata_chunk_id = self.metadata.get(
            "chunk_id"
        )

        if (
            metadata_chunk_id is not None
            and metadata_chunk_id != self.chunk_id
        ):
            raise ValueError(
                "Metadata chunk ID does not match result"
            )

    @property
    def content_type(self) -> str:
        """
        Return the original document content type.
        """

        return self.metadata.get(
            "content_type",
            self.modality
        )

    @property
    def source(self) -> str | None:
        """
        Return the source document name.
        """

        return self.metadata.get("source")

    @property
    def page(self) -> int | None:
        """
        Return the original page number.
        """

        return self.metadata.get("page")

    def to_dict(self) -> dict[str, Any]:
        
        """
        Convert the search result into a dictionary.
        """

        return {
            "chunk_id": self.chunk_id,
            "score": self.score,
            "content": self.content,
            "metadata": deepcopy(self.metadata),
            "modality": self.modality,
            "model_name": self.model_name
        }
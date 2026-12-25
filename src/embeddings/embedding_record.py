from dataclasses import dataclass     #automatically generates common class methods
from typing import Literal, Any     #Literal : retricts allowed values in type annotations, any : allow value of any tyoe
from copy import deepcopy

import numpy as np

from langchain_core.documents import Document


# Supported embedding modalities.
Modality = Literal["text", "image"]


@dataclass
class EmbeddingRecord:
    """
    Associate an embedding vector with its original
    document content, metadata and embedding model.
    """
    #no need for self.something now
    chunk_id: str

    vector: np.ndarray

    content: str

    metadata: dict[str, Any]

    modality: Modality

    model_name: str

    normalized: bool

    def __post_init__(self) -> None:    #It is automatically executed immediately after the generated __init__() method.
        """
        Validate and standardize the embedding record.
        """

        if not isinstance(self.chunk_id, str):
            raise TypeError(
                "Chunk ID must be a string"
            )

        if not self.chunk_id.strip():
            raise ValueError(
                "Chunk ID cannot be empty"
            )

        if self.modality not in {"text", "image"}:
            raise ValueError(
                f"Unsupported modality: {self.modality}"
            )

        if not isinstance(self.model_name, str):
            raise TypeError(
                "Model name must be a string"
            )

        if not self.model_name.strip():
            raise ValueError(
                "Model name cannot be empty"
            )

        if not isinstance(self.content, str):
            raise TypeError(
                "Content must be a string"
            )

        if not isinstance(self.metadata, dict):
            raise TypeError(
                "Metadata must be a dictionary"
            )

        if not isinstance(self.normalized, bool):
            raise TypeError(
                "Normalized must be a boolean"
            )

        # Standardize the vector data type.
        self.vector = np.array(
            self.vector,
            dtype=np.float32,
            copy=True
        )

        # Each record must contain exactly one vector.
        if self.vector.ndim != 1:
            raise ValueError(
                "Embedding vector must be one-dimensional"
            )

        if self.vector.size == 0:
            raise ValueError(
                "Embedding vector cannot be empty"
            )

        # Reject NaN and infinite values.
        if not np.isfinite(self.vector).all():
            raise ValueError(
                "Embedding contains non-finite values"
            )

        # Verify that the vector has a valid magnitude.
        norm = np.linalg.norm(
            self.vector.astype(np.float64)
        )

        if norm == 0:
            raise ValueError(
                "Embedding vector cannot be zero"
            )

        # Verify the normalization claim.
        if self.normalized and not np.isclose(
            norm,
            1.0,
            atol=1e-5
        ):
            raise ValueError(
                "Normalized embedding must have unit norm"
            )

        # Protect against changes to input metadata.
        self.metadata = deepcopy(self.metadata)

        # Ensure metadata identity is consistent.
        existing_id = self.metadata.get("chunk_id")

        if (
            existing_id is not None
            and existing_id != self.chunk_id
        ):
            raise ValueError(
                "Chunk ID does not match metadata"
            )

        self.metadata["chunk_id"] = self.chunk_id

    @property
    def dimension(self) -> int:
        """
        Return the embedding vector dimension.
        """

        return int(self.vector.shape[0])

    @property
    def content_type(self) -> str:
        """
        Return the original document content type.
        """

        return self.metadata.get(
            "content_type",
            "text"
        )

    @classmethod
    def from_document(
        cls,
        document: Document,
        vector: np.ndarray,
        modality: Modality,
        model_name: str,
        normalized: bool
    ) -> "EmbeddingRecord":
        """
        Construct an embedding record from a
        chunked LangChain Document.
        """

        chunk_id = document.metadata.get("chunk_id")

        if not chunk_id:
            raise ValueError(
                "Document does not contain a chunk ID"
            )

        return cls(
            chunk_id=chunk_id,
            vector=vector,
            content=document.page_content,
            metadata=document.metadata,
            modality=modality,
            model_name=model_name,
            normalized=normalized
        )

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the record into a dictionary
        suitable for further serialization.
        """

        return {
            "chunk_id": self.chunk_id,
            "vector": self.vector.tolist(),
            "content": self.content,
            "metadata": deepcopy(self.metadata),
            "modality": self.modality,
            "model_name": self.model_name,
            "normalized": self.normalized,
            "dimension": self.dimension
        }
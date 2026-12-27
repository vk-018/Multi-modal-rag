from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from src.embeddings.embedding_record import (
    EmbeddingRecord,
    Modality
)

from src.vectorstore.search_result import (
    SearchResult
)


class BaseVectorStore(ABC):
    """
    Define a common interface for vector database
    implementations.

    Supports multimodal indexing, similarity search,
    metadata filtering and document management.
    """

    @abstractmethod
    def ensure_collections(self) -> None:
        """
        Create required collections if they do not exist.

        Validate existing collection configurations
        without deleting stored data.
        """

        pass

    @abstractmethod
    def upsert(
        self,
        records: list[EmbeddingRecord]
    ) -> int:
        """
        Insert or update embedding records.

        Route records to the appropriate collection
        based on their modality.

        Returns:
            Number of records successfully processed.
        """

        pass

    @abstractmethod
    def search(
        self,
        query_vector: np.ndarray,
        modality: Modality,
        model_name: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None
    ) -> list[SearchResult]:
        """
        Perform similarity search within a specific
        embedding space.

        Args:
            query_vector:
                Query embedding.

            modality:
                Target embedding modality.

            model_name:
                Model used to generate the query vector.

            top_k:
                Maximum number of results.

            filters:
                Optional metadata equality conditions.

            score_threshold:
                Optional minimum similarity score.

        Returns:
            Search results ordered from most relevant
            to least relevant.
        """

        pass

    @abstractmethod
    def delete(
        self,
        chunk_ids: list[str],
        modality: Modality
    ) -> None:
        """
        Delete records using their original chunk IDs.
        """

        pass

    @abstractmethod
    def delete_document(
        self,
        document_id: str
    ) -> None:
        """
        Delete all chunks belonging to a document
        across all modality collections.
        """

        pass

    @abstractmethod
    def count(
        self,
        modality: Modality,
        filters: dict[str, Any] | None = None
    ) -> int:
        """
        Return the number of records matching the
        specified modality and optional filters.
        """

        pass

    @abstractmethod
    def close(self) -> None:
        """
        Release database resources and connections.
        """

        pass

    @abstractmethod
    def replace_document(
        self,
        document_id: str,
        records: list[EmbeddingRecord]
    ) -> int:
        """
        Replace indexed document records and
        remove stale chunks.

        Returns the number of upserted records.
        """

        raise NotImplementedError
from typing import Any

from src.core.logger import logger

from src.embeddings.text_embedder import TextEmbedder

from src.vectorstore.base_vectorstore import BaseVectorStore
from src.vectorstore.search_result import SearchResult


class DenseRetriever:
    """
    Retrieve relevant text, table and OCR chunks
    using semantic similarity.
    """

    def __init__(
        self,
        vector_store: BaseVectorStore,
        embedder: TextEmbedder | None = None
    ):

        self.vector_store = vector_store

        self.embedder = (
            embedder if embedder is not None
            else TextEmbedder()
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None
    ) -> list[SearchResult]:
        """
        Generate a query embedding and retrieve
        semantically relevant document chunks.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")

        if top_k <= 0:
            raise ValueError("Top K must be positive")

        query = query.strip()

        logger.info(
            "dense_retrieval_started",
            top_k=top_k
        )

        # Generate the query embedding.
        query_vector = self.embedder.embed_query(query)

        # Search the text collection.
        results = self.vector_store.search(
            query_vector=query_vector,
            modality="text",
            model_name=self.embedder.model_name,
            top_k=top_k,
            filters=filters,
            score_threshold=score_threshold
        )

        logger.info(
            "dense_retrieval_completed",
            result_count=len(results)
        )

        return results
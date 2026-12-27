from typing import Any

from src.core.logger import logger

from src.embeddings.image_embedder import ImageEmbedder

from src.vectorstore.base_vectorstore import BaseVectorStore
from src.vectorstore.search_result import SearchResult


class ImageRetriever:
    """
    Retrieve relevant images using natural
    language queries and CLIP embeddings.
    """

    def __init__(
        self,
        vector_store: BaseVectorStore,
        embedder: ImageEmbedder | None = None
    ):

        self.vector_store = vector_store

        self.embedder = (
            embedder if embedder is not None
            else ImageEmbedder()
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None
    ) -> list[SearchResult]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")

        if top_k <= 0:
            raise ValueError("Top K must be positive")

        # Generate a text embedding using CLIP.
        query_vector = self.embedder.embed_query(
            query.strip()
        )

        # Search the image collection.
        results = self.vector_store.search(
            query_vector=query_vector,
            modality="image",
            model_name=self.embedder.model_name,
            top_k=top_k,
            filters=filters,
            score_threshold=score_threshold
        )

        logger.info(
            "image_retrieval_completed",
            result_count=len(results)
        )

        return results
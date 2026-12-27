from dataclasses import dataclass
from typing import Any
from time import perf_counter

from src.core.logger import logger

from src.retrieval import (
    DenseRetriever,
    SparseRetriever,
    HybridRetriever,
    ImageRetriever,
    Reranker
)

from src.vectorstore.qdrant_store import QdrantStore
from src.vectorstore.search_result import SearchResult


@dataclass
class RetrievalResult:
    """
    Store retrieved text and image results separately.
    """

    query: str

    text_results: list[SearchResult]

    image_results: list[SearchResult]


class RetrievalPipeline:
    """
    Combine hybrid text retrieval, cross-encoder
    reranking and CLIP-based image retrieval.
    """

    def __init__(
        self,
        vector_store: QdrantStore
    ):

        self.hybrid_retriever = HybridRetriever(
            dense_retriever=DenseRetriever(vector_store),
            sparse_retriever=SparseRetriever(vector_store)
        )

        self.image_retriever = ImageRetriever(
            vector_store
        )

        self.reranker = Reranker()

    def retrieve(
        self,
        query: str,
        text_top_k: int = 5,
        image_top_k: int = 3,
        filters: dict[str, Any] | None = None
    ) -> RetrievalResult:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")

        if text_top_k <= 0:
            raise ValueError("Text Top K must be positive")

        if image_top_k < 0:
            raise ValueError("Image Top K cannot be negative")

        query = query.strip()

        start_time = perf_counter()

        # Step 1: Retrieve text candidates using
        # dense retrieval, BM25 and RRF.
        text_candidates = self.hybrid_retriever.retrieve(
            query=query,
            top_k=text_top_k * 2,
            filters=filters
        )

        # Step 2: Rerank the retrieved text candidates.
        text_results = self.reranker.rerank(
            query=query,
            results=text_candidates,
            top_k=text_top_k
        )

        # Step 3: Retrieve relevant images using CLIP.
        image_results = []

        if image_top_k > 0:

            image_results = self.image_retriever.retrieve(
                query=query,
                top_k=image_top_k,
                filters=filters
            )

        logger.info(
            "retrieval_pipeline_completed",
            text_count=len(text_results),
            image_count=len(image_results),
            duration_seconds=round(
                perf_counter() - start_time,
                3
            )
        )

        # Step 4: Return the combined retrieval result.
        return RetrievalResult(
            query=query,
            text_results=text_results,
            image_results=image_results
        )
from collections import defaultdict
from dataclasses import replace
from typing import Any

from src.core.logger import logger

from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.sparse_retriever import SparseRetriever

from src.vectorstore.search_result import SearchResult


def reciprocal_rank_fusion(
    ranked_lists: list[list[SearchResult]],
    top_k: int = 5,
    k: int = 60
) -> list[SearchResult]:
    """
    Combine multiple ranked result lists
    using Reciprocal Rank Fusion.
    """

    if k <= 0:
        raise ValueError("RRF constant must be positive")

    if top_k <= 0:
        raise ValueError("Top K must be positive")

    fused_scores = defaultdict(float)

    documents = {}

    for ranked_results in ranked_lists:

        seen = set()

        for rank, result in enumerate(
            ranked_results,
            start=1
        ):

            # Include modality to avoid collisions
            # between different collections.
            key = (result.modality, result.chunk_id)

            # Prevent duplicate contributions
            # from the same ranked list.
            if key in seen:
                continue

            seen.add(key)

            fused_scores[key] += 1 / (k + rank)

            documents[key] = result

    # Sort chunks by their combined RRF scores.
    ranked_ids = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True
    )[:top_k]

    return [
        replace(
            documents[key],
            score=fused_scores[key]
        )
        for key in ranked_ids
    ]


class HybridRetriever:
    """
    Combine dense and sparse text retrieval.
    """

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: SparseRetriever
    ):

        self.dense_retriever = dense_retriever

        self.sparse_retriever = sparse_retriever

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None
    ) -> list[SearchResult]:

        if top_k <= 0:
            raise ValueError("Top K must be positive")

        # Retrieve a larger candidate pool
        # before combining the results.
        candidate_k = top_k * 2

        dense_results = self.dense_retriever.retrieve(
            query=query,
            top_k=candidate_k,
            filters=filters
        )

        sparse_results = self.sparse_retriever.retrieve(
            query=query,
            top_k=candidate_k,
            filters=filters
        )

        results = reciprocal_rank_fusion(
            ranked_lists=[
                dense_results,
                sparse_results
            ],
            top_k=top_k
        )

        logger.info(
            "hybrid_retrieval_completed",
            dense_count=len(dense_results),
            sparse_count=len(sparse_results),
            result_count=len(results)
        )

        return results
from dataclasses import replace

from sentence_transformers import CrossEncoder

from src.core.config import config
from src.core.logger import logger

from src.embeddings.embedding_utils import resolve_device

from src.vectorstore.search_result import SearchResult


class Reranker:
    """
    Rerank retrieved text chunks using a
    pretrained cross-encoder.
    """

    def __init__(self):

        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            device=resolve_device(
                config.EMBEDDING_DEVICE
            ),
            max_length=512
        )

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int = 5
    ) -> list[SearchResult]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")

        if top_k <= 0:
            raise ValueError("Top K must be positive")

        if not results:
            return []

        # This cross-encoder supports text only.
        if any(result.modality != "text" for result in results):
            raise ValueError(
                "Reranker supports text results only"
            )

        # Construct query-document pairs.
        pairs = [
            (query, result.content)
            for result in results
        ]

        # Predict relevance scores in batches.
        scores = self.model.predict(
            pairs,
            batch_size=16,
            show_progress_bar=False
        )

        # Replace original retrieval scores
        # with cross-encoder relevance scores.
        reranked_results = [
            replace(
                result,
                score=float(score)
            )
            for result, score in zip(results, scores)
        ]

        # Sort by relevance.
        reranked_results.sort(
            key=lambda result: result.score,
            reverse=True
        )

        logger.info(
            "reranking_completed",
            candidate_count=len(results),
            result_count=min(
                top_k,
                len(reranked_results)
            )
        )

        return reranked_results[:top_k]
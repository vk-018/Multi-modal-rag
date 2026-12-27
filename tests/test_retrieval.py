from unittest.mock import MagicMock, patch

import numpy as np

from src.vectorstore.search_result import SearchResult

from src.retrieval import (
    SparseRetriever,
    reciprocal_rank_fusion,
    Reranker
)

from src.retrieval.sparse_retriever import tokenize

from src.pipeline.retrieval_pipeline import RetrievalPipeline


def create_result(
    chunk_id,
    content="Sample content",
    score=0.5,
    modality="text"
):

    return SearchResult(
        chunk_id=chunk_id,
        content=content,
        score=score,
        metadata={
            "source": "sample.pdf",
            "page": 1,
            "content_type": modality
        },
        modality=modality,
        model_name="test-model"
    )

def test_retrieval_pipeline():

    with (
        patch(
            "src.pipeline.retrieval_pipeline.DenseRetriever"
        ),
        patch(
            "src.pipeline.retrieval_pipeline.SparseRetriever"
        ),
        patch(
            "src.pipeline.retrieval_pipeline.HybridRetriever"
        ) as mock_hybrid,
        patch(
            "src.pipeline.retrieval_pipeline.ImageRetriever"
        ) as mock_image,
        patch(
            "src.pipeline.retrieval_pipeline.Reranker"
        ) as mock_reranker
    ):

        text_result = create_result("text_001")

        image_result = create_result(
            "image_001",
            content="",
            modality="image"
        )

        mock_hybrid.return_value.retrieve.return_value = [
            text_result
        ]

        mock_reranker.return_value.rerank.return_value = [
            text_result
        ]

        mock_image.return_value.retrieve.return_value = [
            image_result
        ]

        pipeline = RetrievalPipeline(
            vector_store=MagicMock()
        )

        result = pipeline.retrieve(
            query="Sample query"
        )

        assert len(result.text_results) == 1

        assert len(result.image_results) == 1

        mock_hybrid.return_value.retrieve.assert_called_once_with(
            query="Sample query",
            top_k=10,
            filters=None
        )

        mock_reranker.return_value.rerank.assert_called_once_with(
            query="Sample query",
            results=[text_result],
            top_k=5
        )

        mock_image.return_value.retrieve.assert_called_once_with(
            query="Sample query",
            top_k=3,
            filters=None
        )


def test_reranking():

    with patch(
        "src.retrieval.reranker.CrossEncoder"
    ) as mock_model:

        mock_model.return_value.predict.return_value = (
            np.array([0.2, 0.9, 0.5])
        )

        reranker = Reranker()

        candidates = [
            create_result("A"),
            create_result("B"),
            create_result("C")
        ]

        results = reranker.rerank(
            query="Sample query",
            results=candidates,
            top_k=2
        )

        assert [
            result.chunk_id
            for result in results
        ] == ["B", "C"]
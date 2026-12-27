import re

from dataclasses import replace
from typing import Any

import numpy as np

from rank_bm25 import BM25Okapi

from src.core.logger import logger
from src.vectorstore.qdrant_store import QdrantStore
from src.vectorstore.search_result import SearchResult


def tokenize(text: str) -> list[str]:
    """
    Convert text into lowercase tokens.

    Preserve underscores and hyphens inside
    technical identifiers.
    """

    return re.findall(
        r"\w+(?:-\w+)*",
        text.lower()
    )


class SparseRetriever:
    """
    Perform keyword-based retrieval using BM25.
    """

    def __init__(
        self,
        vector_store: QdrantStore
    ):

        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None
    ) -> list[SearchResult]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")

        if top_k <= 0:
            raise ValueError("Top K must be positive")

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        # Retrieve the eligible text chunks.
        documents = self.vector_store.get_documents(
            modality="text",
            filters=filters
        )

        if not documents:
            return []

        # Tokenize the document corpus.
        tokenized_corpus = [
            tokenize(document.content)
            for document in documents
        ]

        if not any(tokenized_corpus):
            return []

        # Build the BM25 index.
        bm25 = BM25Okapi(tokenized_corpus)

        # Calculate relevance scores.
        scores = bm25.get_scores(query_tokens)

        query_terms = set(query_tokens)

        # Exclude documents without any matching terms.
        # BM25Okapi scores are not guaranteed to be positive.
        matching_indices = [
            index
            for index, tokens in enumerate(tokenized_corpus)
            if query_terms.intersection(tokens)
        ]

        # Sort matching documents by BM25 relevance.
        ranked_indices = sorted(
            matching_indices,
            key=lambda index: scores[index],
            reverse=True
        )[:top_k]

        results = [
            replace(
                documents[index],
                score=float(scores[index])
            )
            for index in ranked_indices
        ]

        logger.info(
            "sparse_retrieval_completed",
            corpus_size=len(documents),
            result_count=len(results)
        )

        return results
from dataclasses import dataclass, asdict
from time import perf_counter
from typing import Any

from src.core.logger import logger

from src.pipeline.retrieval_pipeline import RetrievalPipeline

from src.generation.llm_client import LLMClient

from src.generation.context_builder import build_context

from src.generation.prompts import (
    RAG_SYSTEM_PROMPT,
    build_prompt
)

from src.generation.citations import resolve_citations


INSUFFICIENT_CONTEXT = (
    "Insufficient information in the provided documents."
)


@dataclass
class RAGResult:
    """
    Represent the final RAG response.
    """

    query: str

    answer: str

    citations: list[dict]

    invalid_citations: list[str]

    duration_seconds: float

    def to_dict(self) -> dict:

        return asdict(self)


class RAGPipeline:
    """
    Combine retrieval, context construction,
    LLM generation and citation resolution.
    """

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        llm: LLMClient | None = None
    ):

        self.retrieval_pipeline = retrieval_pipeline

        self.llm = (
            llm if llm is not None
            else LLMClient()
        )

    def query(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None
    ) -> RAGResult:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")

        if top_k <= 0:
            raise ValueError("Top K must be positive")

        query = query.strip()

        start_time = perf_counter()

        # Step 1: Retrieve relevant text chunks.
        retrieval_result = self.retrieval_pipeline.retrieve(
            query=query,
            text_top_k=top_k,
            image_top_k=0,
            filters=filters
        )

        answer = INSUFFICIENT_CONTEXT

        citations = []

        invalid_citations = []

        # Skip the LLM call if no evidence was retrieved.
        if retrieval_result.text_results:

            # Step 2: Construct the context.
            context, sources = build_context(
                retrieval_result.text_results
            )

            # Step 3: Construct the prompt.
            prompt = build_prompt(
                query=query,
                context=context
            )

            # Step 4: Generate the answer.
            generated_answer = self.llm.generate(
                prompt=prompt,
                system_instruction=RAG_SYSTEM_PROMPT
            )

            # Step 5: Resolve citations.
            citations, invalid_citations = resolve_citations(
                answer=generated_answer,
                sources=sources
            )

            # Accept an explicit abstention.
            if generated_answer == INSUFFICIENT_CONTEXT:

                answer = generated_answer

            # Reject answers with invalid or missing citations.
            elif invalid_citations or not citations:

                logger.warning(
                    "citation_validation_failed",
                    invalid_citations=invalid_citations,
                    valid_count=len(citations)
                )

                answer = (
                    "Unable to generate an answer "
                    "with valid source citations."
                )

                citations = []

            else:

                answer = generated_answer

        duration = round(
            perf_counter() - start_time,
            3
        )

        logger.info(
            "rag_pipeline_completed",
            citation_count=len(citations),
            duration_seconds=duration
        )

        return RAGResult(
            query=query,
            answer=answer,
            citations=citations,
            invalid_citations=invalid_citations,
            duration_seconds=duration
        )
from collections import deque
from dataclasses import replace
from time import perf_counter
from typing import Any
import json

from src.core.logger import logger

from src.generation.prompts import QUERY_REWRITE_PROMPT

from src.pipeline.rag_pipeline import (
    RAGPipeline,
    RAGResult
)


class ConversationalPipeline:
    """
    Add conversation memory and standalone
    query rewriting to the existing RAG pipeline.
    """

    def __init__(
        self,
        rag_pipeline: RAGPipeline,
        max_history: int = 5
    ):

        if max_history <= 0:
            raise ValueError(
                "Max history must be positive"
            )

        self.rag_pipeline = rag_pipeline

        # Reuse the existing Gemini client.
        self.llm = rag_pipeline.llm

        # Retain only the most recent turns.
        self.history = deque(maxlen=max_history)

    def rewrite_query(
        self,
        query: str
    ) -> str:

        # The first question has no previous context.
        if not self.history:
            return query

        # Format conversation history.
        history_text = json.dumps(
            list(self.history),
            ensure_ascii=False
        )

        prompt = f"""
Conversation history:
{history_text}

Latest user question:
{query}

Rewrite the latest question into a
standalone question.
"""

        rewritten_query = self.llm.generate(
            prompt=prompt,
            system_instruction=QUERY_REWRITE_PROMPT
        )

        return rewritten_query.strip() or query

    def query(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        image_top_k: int = 3
    ) -> RAGResult:

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Query must be a non-empty string"
            )

        query = query.strip()

        start_time = perf_counter()

        # Step 1: Resolve conversational references.
        standalone_query = self.rewrite_query(query)

        logger.info(
            "conversation_query_rewritten",
            changed=standalone_query != query
        )

        # Step 2: Execute the existing RAG pipeline.
        result = self.rag_pipeline.query(
            query=standalone_query,
            top_k=top_k,
            filters=filters,
            image_top_k=image_top_k
        )

        # Step 3: Store the completed interaction.
        self.history.append({
            "question": query,
            "standalone_query": standalone_query,
            "answer": result.answer
        })

        # Include query rewriting in total latency.
        duration = round(
            perf_counter() - start_time,
            3
        )

        # Return the original user question.
        return replace(
            result,
            query=query,
            duration_seconds=duration
        )

    def clear_history(self) -> None:

        self.history.clear()
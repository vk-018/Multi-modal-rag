from pathlib import Path
from time import perf_counter
from collections import Counter

from langchain_core.documents import Document

from src.core.config import config
from src.core.logger import logger

from src.ingestion.document_loader import (
    load_document
)

from src.preprocessing.document_processor import (
    preprocess_documents
)

from src.chunking.document_chunker import (
    chunk_documents
)


def run_ingestion_pipeline(
    file_path: str | Path,
    strategy: str = config.CHUNKING_STRATEGY
) -> list[Document]:
    """
    Execute document ingestion, preprocessing
    and chunking as a unified pipeline.
    """

    file_path = Path(file_path)

    start_time = perf_counter()

    stage = "ingestion"

    logger.info(
        "ingestion_pipeline_started",
        filename=file_path.name,
        chunking_strategy=strategy
    )

    try:

        # Stage 1: Load the document.
        documents = load_document(file_path)

        raw_count = len(documents)

        logger.info(
            "pipeline_ingestion_completed",
            document_count=raw_count
        )

        # Stage 2: Preprocess extracted documents.
        stage = "preprocessing"

        processed_documents = preprocess_documents(
            documents
        )

        processed_count = len(processed_documents)

        logger.info(
            "pipeline_preprocessing_completed",
            document_count=processed_count
        )

        # Stage 3: Generate chunks.
        stage = "chunking"

        chunks = chunk_documents(
            processed_documents,
            strategy=strategy
        )

        # Calculate content-type statistics.
        content_counts = Counter(
            chunk.metadata.get("content_type", "text")
            for chunk in chunks
        )

        elapsed_time = perf_counter() - start_time

        logger.info(
            "ingestion_pipeline_completed",
            filename=file_path.name,
            raw_document_count=raw_count,
            processed_document_count=processed_count,
            chunk_count=len(chunks),
            chunks_by_content_type=dict(content_counts),
            duration_seconds=round(elapsed_time, 3)
        )

        return chunks

    except Exception:

        logger.exception(
            "ingestion_pipeline_failed",
            filename=file_path.name,
            stage=stage,
            duration_seconds=round(
                perf_counter() - start_time, 3
            )
        )

        raise
from pathlib import Path
from time import perf_counter
from collections import Counter

from src.core.config import config
from src.core.logger import logger

from src.pipeline.ingestion_pipeline import (
    run_ingestion_pipeline
)

from src.embeddings.document_embedder import (
    DocumentEmbedder
)

from src.embeddings.embedding_record import (
    EmbeddingRecord
)


def run_embedding_pipeline(
    file_path: str | Path,
    strategy: str = config.CHUNKING_STRATEGY,
    embedder: DocumentEmbedder | None = None
) -> list[EmbeddingRecord]:
    """
    Execute the complete document-to-embedding pipeline.

    Stages:
        1. Document ingestion
        2. Document preprocessing
        3. Document chunking
        4. Multimodal embedding generation
    """

    file_path = Path(file_path)

    start_time = perf_counter()

    stage = "ingestion"

    logger.info(
        "embedding_pipeline_started",
        filename=file_path.name,
        chunking_strategy=strategy
    )

    try:

        # Execute the existing ingestion pipeline.
        chunks = run_ingestion_pipeline(
            file_path=file_path,
            strategy=strategy
        )

        logger.info(
            "embedding_pipeline_ingestion_completed",
            chunk_count=len(chunks)
        )

        # Avoid unnecessary model initialization.
        if not chunks:

            logger.warning(
                "embedding_pipeline_no_chunks",
                filename=file_path.name,
                duration_seconds=round(
                    perf_counter() - start_time,
                    3
                )
            )

            return []

        stage = "embedding"

        # Reuse an injected embedder when provided.
        if embedder is None:

            embedder = DocumentEmbedder()

        records = embedder.embed_documents(
            chunks
        )

        # Verify that every chunk has an embedding.
        if len(records) != len(chunks):

            raise RuntimeError(
                "Embedding count does not match chunk count"
            )

        # Verify that chunk identities and order are preserved.
        expected_ids = [
            chunk.metadata["chunk_id"]
            for chunk in chunks
        ]

        actual_ids = [
            record.chunk_id
            for record in records
        ]

        if expected_ids != actual_ids:

            raise RuntimeError(
                "Embedding records do not match input chunks"
            )

        modality_counts = Counter(
            record.modality
            for record in records
        )

        content_counts = Counter(
            record.content_type
            for record in records
        )

        logger.info(
            "embedding_pipeline_completed",
            filename=file_path.name,
            chunk_count=len(chunks),
            embedding_count=len(records),
            embeddings_by_modality=dict(
                modality_counts
            ),
            embeddings_by_content_type=dict(
                content_counts
            ),
            duration_seconds=round(
                perf_counter() - start_time,
                3
            )
        )

        return records

    except Exception:

        logger.exception(
            "embedding_pipeline_failed",
            filename=file_path.name,
            stage=stage,
            duration_seconds=round(
                perf_counter() - start_time,
                3
            )
        )

        raise
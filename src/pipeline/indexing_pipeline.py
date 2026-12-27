from pathlib import Path
from collections import Counter
from time import perf_counter

from src.core.config import config
from src.core.logger import logger

from src.embeddings.document_embedder import (
    DocumentEmbedder
)

from src.embeddings.embedding_record import (
    EmbeddingRecord
)

from src.vectorstore.base_vectorstore import (
    BaseVectorStore
)

from src.pipeline.embedding_pipeline import (
    run_embedding_pipeline
)

from src.pipeline.indexing_result import (
    IndexingResult
)

from src.utils.document_identity import (
    generate_file_hash,
    resolve_document_id,
    generate_indexed_chunk_id
)


def prepare_indexing_records(
    records: list[EmbeddingRecord],
    document_id: str,
    file_hash: str
) -> list[EmbeddingRecord]:
    """
    Associate embedding records with a stable
    logical document identity.
    """

    prepared_records = []

    for record in records:

        # Preserve existing ingestion metadata.
        metadata = dict(record.metadata)

        original_chunk_id = record.chunk_id

        indexed_chunk_id = (
            generate_indexed_chunk_id(
                document_id=document_id,
                chunk_id=original_chunk_id
            )
        )

        metadata.update({
            "document_id": document_id,

            "file_hash": file_hash,

            "original_chunk_id": original_chunk_id,

            "chunk_id": indexed_chunk_id
        })

        # Create a new record instead of modifying
        # the original embedding record in place.
        prepared_record = EmbeddingRecord(
            chunk_id=indexed_chunk_id,

            vector=record.vector,

            content=record.content,

            metadata=metadata,

            modality=record.modality,

            model_name=record.model_name,

            normalized=record.normalized
        )

        prepared_records.append(
            prepared_record
        )

    return prepared_records


def run_indexing_pipeline(
    file_path: str | Path,

    vector_store: BaseVectorStore,

    document_id: str | None = None,

    strategy: str = config.CHUNKING_STRATEGY,

    embedder: DocumentEmbedder | None = None

) -> IndexingResult:
    """
    Process a document and store its multimodal
    embeddings in the vector database.

    Existing documents are replaced, while new
    documents are indexed normally.
    """

    file_path = Path(file_path)

    start_time = perf_counter()

    stage = "document_identity"

    logger.info(
        "indexing_pipeline_started",
        filename=file_path.name,
        chunking_strategy=strategy
    )

    try:

        # Step 1: Resolve document identity.
        resolved_document_id = (
            resolve_document_id(
                file_path=file_path,
                document_id=document_id
            )
        )

        file_hash = generate_file_hash(
            file_path
        )

        # Step 2: Generate multimodal embeddings.
        stage = "embedding"

        records = run_embedding_pipeline(
            file_path=file_path,
            strategy=strategy,
            embedder=embedder
        )

        if not records:

            raise ValueError(
                "Document produced no embedding records"
            )

        # Detect file modifications that occurred
        # while ingestion and embedding were running.
        if generate_file_hash(file_path) != file_hash:

            raise RuntimeError(
                "Document changed during indexing"
            )

        # Step 3: Prepare records for storage.
        stage = "record_preparation"

        records = prepare_indexing_records(
            records=records,
            document_id=resolved_document_id,
            file_hash=file_hash
        )

        # Step 4: Initialize collections.
        stage = "collection_initialization"

        vector_store.ensure_collections()

        # Step 5: Determine whether the document
        # already exists in the vector database.
        stage = "document_lookup"

        filters = {
            "document_id": resolved_document_id
        }

        existing_text_count = vector_store.count(
            modality="text",
            filters=filters
        )

        existing_image_count = vector_store.count(
            modality="image",
            filters=filters
        )

        existing_count = (
            existing_text_count
            + existing_image_count
        )

        # Step 6: Insert or replace document records.
        stage = "vector_indexing"

        if existing_count > 0:

            indexed_count = (
                vector_store.replace_document(
                    document_id=resolved_document_id,
                    records=records
                )
            )

            operation = "replaced"

        else:

            indexed_count = vector_store.upsert(
                records
            )

            operation = "indexed"

        # Verify the number of processed records.
        if indexed_count != len(records):

            raise RuntimeError(
                "Indexed record count mismatch"
            )

        # Step 7: Generate indexing statistics.
        stage = "result_generation"

        modality_counts = Counter(
            record.modality
            for record in records
        )

        content_type_counts = Counter(
            record.content_type
            for record in records
        )

        result = IndexingResult(
            document_id=resolved_document_id,

            file_hash=file_hash,

            source=file_path.name,

            operation=operation,

            total_records=indexed_count,

            text_records=modality_counts["text"],

            image_records=modality_counts["image"],

            content_type_counts=dict(
                content_type_counts
            ),

            duration_seconds=round(
                perf_counter() - start_time,
                3
            )
        )

        logger.info(
            "indexing_pipeline_completed",
            **result.to_dict()
        )

        return result

    except Exception:

        logger.exception(
            "indexing_pipeline_failed",

            filename=file_path.name,

            stage=stage,

            duration_seconds=round(
                perf_counter() - start_time,
                3
            )
        )

        raise
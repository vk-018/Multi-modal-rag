import hashlib
import json

from collections import Counter
from copy import deepcopy

from langchain_core.documents import Document

from src.core.config import config
from src.core.logger import logger

from src.chunking.fixed_size_chunker import (
    fixed_size_chunking
)
from src.chunking.recursive_chunker import (
    recursive_chunking
)
from src.chunking.token_chunker import (
    token_chunking
)
from src.chunking.token_recursive_chunker import (
    token_recursive_chunking
)
from src.chunking.table_chunker import (
    TableSizeError, table_chunking
)
from src.chunking.image_chunker import (
    image_chunking
)


# Map strategy names to their implementations.
TEXT_CHUNKERS = {
    "fixed_size": fixed_size_chunking,
    "recursive": recursive_chunking,
    "token": token_chunking,
    "token_recursive": token_recursive_chunking
}


def generate_chunk_id(
    document: Document
) -> str:
    """
    Generate a deterministic chunk ID using
    document identity, chunk metadata and content.
    """

    metadata = document.metadata

    # Construct the identity of the chunk.
    identity = {
        "document_id": metadata.get("document_id"),
        "source": metadata.get("source"),
        "page": metadata.get("page"),
        "content_type": metadata.get("content_type"),
        "parent_index": metadata.get("parent_index"),
        "chunk_index": metadata.get("chunk_index"),
        "chunking_strategy": metadata.get(
            "chunking_strategy"
        ),
        "chunk_start": metadata.get("chunk_start"),
        "chunk_end": metadata.get("chunk_end"),
        "row_start": metadata.get("row_start"),
        "row_end": metadata.get("row_end"),
        "image_path": metadata.get("image_path"),
        "bbox": metadata.get("bbox"),
        "content": document.page_content
    }

    # Convert the identity into a stable string.
    serialized = json.dumps(
        identity,
        sort_keys=True,
        ensure_ascii=False,
        default=str
    )

    # Generate a SHA-256 hash.
    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def chunk_documents(
    documents: list[Document],
    strategy: str = config.CHUNKING_STRATEGY
) -> list[Document]:
    """
    Route documents to appropriate chunkers based
    on content type and the selected text strategy.
    """

    # Validate the requested text strategy.
    if strategy not in TEXT_CHUNKERS:

        raise ValueError(
            f"Unsupported chunking strategy: {strategy}"
        )

    logger.info(
        "document_chunking_started",
        document_count=len(documents),
        text_strategy=strategy
    )

    chunks: list[Document] = []

    content_counts = Counter()

    # Select the text chunking function.
    text_chunker = TEXT_CHUNKERS[strategy]

    # Select parameters based on the measurement unit.
    if strategy in {"fixed_size", "recursive"}:

        chunk_size = config.CHAR_CHUNK_SIZE
        chunk_overlap = config.CHAR_CHUNK_OVERLAP

    else:

        chunk_size = config.CHUNK_SIZE
        chunk_overlap = config.CHUNK_OVERLAP

    for parent_index, document in enumerate(documents):

        # Copy metadata to avoid modifying the input.
        metadata = deepcopy(document.metadata)

        content_type = metadata.get(
            "content_type", "text"
        )

        # Normalize content type.
        content_type = str(content_type).strip().lower()

        metadata.update({
            "content_type": content_type,
            "parent_index": parent_index
        })

        parent_document = Document(
            page_content=document.page_content,
            metadata=metadata
        )

        # Route tables to the table chunker.
        if content_type == "table":

            try:
                document_chunks = table_chunking(
                    [parent_document],
                    chunk_size=config.CHUNK_SIZE
                )
            except TableSizeError as exc:
                logger.warning(
                    "table_token_fallback",
                    reason=str(exc),
                    page=metadata.get("page"),
                    table_number=metadata.get("table_number"),
                )
                document_chunks = token_chunking(
                    [parent_document],
                    chunk_size=config.CHUNK_SIZE,
                    chunk_overlap=config.CHUNK_OVERLAP,
                )

        # Preserve images as independent documents.
        elif content_type == "image":

            document_chunks = image_chunking(
                [parent_document]
            )

        # Process normal text and OCR text.
        elif content_type in {"text", "ocr"}:

            document_chunks = text_chunker(
                [parent_document],
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )

        # Reject unsupported content types.
        else:

            logger.error(
                "unsupported_content_type",
                content_type=content_type,
                source=metadata.get("source")
            )

            raise ValueError(
                f"Unsupported content type: {content_type}"
            )

        for chunk in document_chunks:

            # Generate a deterministic chunk ID.
            chunk_id = generate_chunk_id(chunk)

            chunk.metadata["chunk_id"] = chunk_id

            # Maintain a global chunk index.
            chunk.metadata["global_chunk_index"] = (
                len(chunks)
            )

            chunks.append(chunk)

            content_counts[content_type] += 1

    logger.info(
        "document_chunking_completed",
        input_document_count=len(documents),
        output_chunk_count=len(chunks),
        chunks_by_content_type=dict(content_counts),
        text_strategy=strategy
    )

    return chunks
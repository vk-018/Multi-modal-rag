from langchain_core.documents import Document

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from src.core.config import config
from src.core.logger import logger

from src.chunking.token_chunker import get_tokenizer


def token_recursive_chunking(
    documents: list[Document],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP
) -> list[Document]:
    """
    Recursively split documents using token-based
    length measurement while preserving natural
    text boundaries and original metadata.
    """

    # Validate chunking parameters.
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            "Overlap must be non-negative and "
            "smaller than chunk size"
        )

    # Reuse the cached tokenizer.
    tokenizer = get_tokenizer()

    # Define token-based length measurement.
    def count_tokens(text: str) -> int:

        return len(
            tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=False,
                verbose=False
            )
        )

    # Initialize the recursive splitter.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=count_tokens,
        separators=[
            "\n\n",
            "\n",
            ". ",
            "? ",
            "! ",
            " ",
            ""
        ],
        add_start_index=True
    )

    chunks: list[Document] = []

    logger.info(
        "token_recursive_chunking_started",
        document_count=len(documents),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        tokenizer=config.EMBEDDING_MODEL
    )

    for document in documents:

        # Skip empty documents.
        if not document.page_content.strip():
            continue

        # Perform recursive token-aware splitting.
        document_chunks = splitter.split_documents(
            [document]
        )

        for chunk_index, chunk in enumerate(
            document_chunks
        ):

            # Measure the actual resulting token count.
            token_count = count_tokens(
                chunk.page_content
            )

            # Prevent oversized chunks from proceeding.
            if token_count > chunk_size:

                logger.error(
                    "chunk_token_limit_exceeded",
                    chunk_index=chunk_index,
                    token_count=token_count,
                    chunk_size=chunk_size
                )

                raise ValueError(
                    "Generated chunk exceeds token limit"
                )

            start = chunk.metadata.pop(
                "start_index", -1
            )

            # Preserve existing metadata and add
            # chunk-specific information.
            chunk.metadata.update({
                "chunk_index": chunk_index,
                "chunking_strategy": "token_recursive",
                "chunk_start": start,
                "chunk_end": (
                    start + len(chunk.page_content)
                    if start >= 0 else -1
                ),
                "chunk_length": len(chunk.page_content),
                "token_count": token_count
            })

            chunks.append(chunk)

    logger.info(
        "token_recursive_chunking_completed",
        chunk_count=len(chunks)
    )

    return chunks
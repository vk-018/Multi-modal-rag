from functools import lru_cache

from transformers import AutoTokenizer   #AutoTokenizer automatically loads the appropriate tokenizer for the specified model.
from langchain_core.documents import Document

from src.core.config import config
from src.core.logger import logger


@lru_cache(maxsize=1)   #Without caching, every call to get_tokenizer() would initialize the tokenizer again.
def get_tokenizer():
    """
    Load and cache the embedding model's tokenizer.
    """

    logger.info(
        "tokenizer_loading_started",
        model=config.EMBEDDING_MODEL
    )

    tokenizer = AutoTokenizer.from_pretrained(           #after one retrieval it will be stored in cache and later calls will be for cache
        config.EMBEDDING_MODEL,
        use_fast=True
    )

    logger.info(
        "tokenizer_loading_completed",
        model=config.EMBEDDING_MODEL
    )

    return tokenizer


def token_chunking(
    documents: list[Document],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP
) -> list[Document]:
    """
    Split documents into token-based chunks while
    preserving original text and document metadata.
    """

    # Validate chunking parameters.
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            "Overlap must be non-negative and "
            "smaller than chunk size"
        )

    tokenizer = get_tokenizer()

    chunks: list[Document] = []

    step = chunk_size - chunk_overlap

    logger.info(
        "token_chunking_started",
        document_count=len(documents),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    for document in documents:

        text = document.page_content

        # Skip empty documents.
        if not text.strip():
            continue

        # Tokenize without truncating the input.
        encoding = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,     #Each offset tells us where the token exists in the original text. kind of indexing
            truncation=False,
            verbose=False
        )

        token_ids = encoding["input_ids"]
        offsets = encoding["offset_mapping"]

        total_tokens = len(token_ids)

        chunk_index = 0

        for start in range(0, total_tokens, step):

            end = min(
                start + chunk_size,
                total_tokens
            )

            # Convert token positions into
            # original character positions.
            char_start = offsets[start][0]
            char_end = offsets[end - 1][1]

            # Preserve original text.
            chunk_text = text[char_start:char_end]


            # we are not using tokenized data, rahter we are using tokens for indexing and then spotting the exact char start anchar end

            metadata = {
                **document.metadata,
                "chunk_index": chunk_index,
                "chunking_strategy": "token",
                "chunk_start": char_start,
                "chunk_end": char_end,
                "chunk_length": len(chunk_text),
                "token_start": start,
                "token_end": end,
                "token_count": end - start
            }

            chunks.append(
                Document(
                    page_content=chunk_text,
                    metadata=metadata
                )
            )

            chunk_index += 1

            # Avoid redundant trailing chunks.
            if end >= total_tokens:
                break

    logger.info(
        "token_chunking_completed",
        chunk_count=len(chunks)
    )

    return chunks
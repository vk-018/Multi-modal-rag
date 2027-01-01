from langchain_core.documents import Document

from src.core.config import config
from src.core.logger import logger

from src.chunking.token_chunker import get_tokenizer


class TableSizeError(ValueError):
    """A header or an individual row cannot fit in a table chunk."""


def table_chunking(
    documents: list[Document],
    chunk_size: int = config.CHUNK_SIZE
) -> list[Document]:
    """
    Split Markdown tables along row boundaries
    while preserving column headers and metadata.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    tokenizer = get_tokenizer()

    def count_tokens(text: str) -> int:
        return len(
            tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=False,
                verbose=False
            )
        )

    chunks: list[Document] = []

    logger.info(
        "table_chunking_started",
        document_count=len(documents),
        chunk_size=chunk_size
    )

    for document in documents:

        text = document.page_content.strip()

        if not text:
            continue

        # Extract non-empty Markdown table lines.
        lines = [
            line for line in text.splitlines()
            if line.strip()
        ]

        # A Markdown table requires a header
        # and a separator line.
        if len(lines) < 2:
            raise ValueError(
                "Invalid Markdown table"
            )

        header = "\n".join(lines[:2])
        rows = lines[2:]

        # Ensure the header fits within the budget.
        if count_tokens(header) > chunk_size:
            raise TableSizeError(
                "Table header exceeds chunk size"
            )

        current_rows: list[str] = []
        chunk_index = 0
        row_start = 0

        def create_chunk(
            selected_rows: list[str],
            index: int,
            start: int
        ) -> Document:

            chunk_text = "\n".join(
                [header, *selected_rows]
            )

            return Document(
                page_content=chunk_text,
                metadata={
                    **document.metadata,
                    "chunk_index": index,
                    "chunking_strategy": "table_row",
                    "chunk_length": len(chunk_text),
                    "token_count": count_tokens(
                        chunk_text
                    ),
                    "row_start": start,
                    "row_end": (
                        start + len(selected_rows)
                    ),
                    "row_count": len(selected_rows)
                }
            )

        for row_index, row in enumerate(rows):

            # Check whether an individual row fits.
            single_row_table = "\n".join(
                [header, row]
            )

            if count_tokens(single_row_table) > chunk_size:

                logger.warning(
                    "table_row_limit_exceeded",
                    row_index=row_index,
                    source=document.metadata.get("source")
                )

                raise TableSizeError(
                    "Table row exceeds chunk size"
                )

            # Try adding the row to the current chunk.
            candidate = "\n".join(
                [header, *current_rows, row]
            )

            if count_tokens(candidate) > chunk_size:

                # Save the existing chunk.
                chunks.append(
                    create_chunk(
                        current_rows,
                        chunk_index,
                        row_start
                    )
                )

                chunk_index += 1
                row_start = row_index
                current_rows = []

            current_rows.append(row)

        # Save the remaining rows.
        # Also preserve tables containing only headers.
        if current_rows or not rows:

            chunks.append(
                create_chunk(
                    current_rows,
                    chunk_index,
                    row_start
                )
            )

    logger.info(
        "table_chunking_completed",
        chunk_count=len(chunks)
    )

    return chunks
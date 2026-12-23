from copy import deepcopy

from langchain_core.documents import Document

from src.core.logger import logger


def image_chunking(
    documents: list[Document]
) -> list[Document]:
    """
    Preserve each extracted image as an
    independent multimodal document.
    """

    chunks: list[Document] = []

    logger.info(
        "image_chunking_started",
        document_count=len(documents)
    )

    for document in documents:

        # Preserve image metadata without
        # modifying the original document.
        metadata = deepcopy(document.metadata)

        metadata.update({
            "chunk_index": 0,
            "chunking_strategy": "image_preserve",
            "is_multimodal": True
        })

        chunks.append(
            Document(
                page_content=document.page_content,
                metadata=metadata
            )
        )

    logger.info(
        "image_chunking_completed",
        chunk_count=len(chunks)
    )

    return chunks
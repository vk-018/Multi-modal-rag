from langchain_core.documents import Document

from src.core.logger import logger

def fixed_size_chunking(documents: list[Document], chunk_size :int=1000,chunk_overlap: int=150) -> list[Document]:
    """
       split documents into fixed size character chunks
       while preserving their original documents
    """

    if chunk_size <=0:
        raise ValueError("chunk size must be more than 0")

    if chunk_overlap <=0 or chunk_overlap > chunk_size:
        raise ValueError(
            "overlap must be more than 0"
            "overlap must be smaller than chunk size"
        )

    chunks: list[Document]=[]

    #cauclate dist btw starting point of two consecutive chunks
    step=chunk_size-chunk_overlap

    logger.info(
        "fixed_size_chunking_started",
        document_count=len(documents),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    for document in documents:
        text=document.page_content

        #ignore empty documents
        if not text.strip():
            continue

        chunk_index=0

        for start in range(0,len(text), step):

            end=min(start+chunk_size,len(text))
            chunk_text= text[start:end]

            # Preserve original document metadata.
            metadata = {
                **document.metadata,
                "chunk_index": chunk_index,
                "chunking_strategy": "fixed_size",
                "chunk_start": start,
                "chunk_end": end,
                "chunk_length": len(chunk_text)
            }

            chunks.append(
                Document(
                    page_content=chunk_text,
                    metadata=metadata
                )
            )

            chunk_index +=1

            #prevent unncessary trailing chunks
            if end>= len(text):
                break

        logger.info(
            "fixed_size_chunking_completed",
            chunk_count=len(chunks)
        )
    
    return chunks

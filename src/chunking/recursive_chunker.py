from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.core.logger import logger

def recursive_chunking(
        documents: list[Document],
        chunk_size:int=1000,
        chunk_overlap: int=150
    )-> list[Document]:
    """spit documents recusively while preserving natural text boundaries"""

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            "Overlap must be non-negative and "
            "smaller than chunk size"
        )

    logger.info(
        "recursive_chunking_started",
        document_count=len(documents),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )   

    #intiallize recurssive text splitter
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            ". ",
            "? ",
            "! ",
            " ",
            ""
        ],
        add_start_index=True   #Instructs LangChain to calculate the starting character position of each chunk within the original input document.
    )

    chunks: list[Document]=[]

    for document in documents:

        #skip empty docuemnts
        if not document.page_content.strip():
            continue

        #split the document and preserve metedata
        document_chunks=splitter.split_documents(
            [document]
        )
#The pop() method performs two operations:
#- Retrieves the value of start_index.
#- Removes start_index from the metadata.
        for chunk_index, chunk in enumerate(document_chunks):

            start=chunk.metadata.pop(
                "start_index",-1
            )

            chunk.metadata.update({
                "chunk_index": chunk_index,
                "chunking_strategy": "recursive",
                "chunk_start": start,
                "chunk_end": (
                    start + len(chunk.page_content)
                    if start >= 0 else -1
                ),
                "chunk_length": len(chunk.page_content)
            })

            chunks.append(chunk)

    logger.info(
        "recursive_chunking_completed",
        chunk_count=len(chunks)
    )

    return chunks




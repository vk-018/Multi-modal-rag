
import hashlib    #produce hash codes
import json    #format of data for sending data over internet
import uuid    #to give a unique id to each document

from pathlib import Path    #handle file navigation

import pymupdf
from langchain_core.documents import Document

from src.core.config import config
from src.core.logger import logger
from src.utils.files_utils import validate_file

from src.ingestion.pdf_loader import load_pdf
from src.ingestion.pdf_layout_loader import load_pdf_layout
from src.ingestion.docx_loader import load_docx
from src.ingestion.txt_loader import load_txt
from src.ingestion.table_loader import load_pdf_tables
from src.ingestion.image_loader import load_pdf_images
from src.ingestion.ocr_loader import load_pdf_ocr


# Supported document extensions.
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def remove_table_text(
    text_documents: list[Document],
    table_documents: list[Document],
    threshold: float = 0.8
) -> list[Document]:
    """
    Remove text blocks that mostly overlap detected tables.
    """

    # Validate the overlap threshold.
    #The threshold determines how much of a text block must overlap a table before it is considered duplicate content.
    if not 0 < threshold <= 1:
        raise ValueError(
            "Threshold must be greater than 0 and at most 1"
        )

    # Group table bounding boxes by page number.   
    tables_by_page: dict[int, list[pymupdf.Rect]] = {}   #{page number, and bbox of all blocks}


    for document in table_documents:

        page = document.metadata["page"]
        bbox = pymupdf.Rect(document.metadata["bbox"])

        tables_by_page.setdefault(page, []).append(bbox)

    filtered_documents: list[Document] = []

    for document in text_documents:

        metadata = document.metadata

        # Keep documents without positional information.
        if "bbox" not in metadata:
            filtered_documents.append(document)
            continue

        page = metadata.get("page")

        text_rect = pymupdf.Rect(metadata["bbox"])
        text_area = text_rect.get_area()

        # Preserve blocks with invalid or zero-sized bounds.
        if text_area <= 0:
            filtered_documents.append(document)
            continue

        is_duplicate = False

        # Compare only against tables on the same page.
        for table_rect in tables_by_page.get(page, []):

            # Calculate the intersection rectangle.
            intersection = text_rect & table_rect

            overlap_ratio = (
                intersection.get_area() / text_area
            )

            if overlap_ratio >= threshold:
                is_duplicate = True
                break

        # Keep only nonduplicate text blocks.
        if not is_duplicate:
            filtered_documents.append(document)

    logger.info(
        "table_text_deduplication_completed",
        original_blocks=len(text_documents),
        retained_blocks=len(filtered_documents),
        removed_blocks=(
            len(text_documents) - len(filtered_documents)
        )
    )

    return filtered_documents


def load_pdf_document(
    file_path: Path
) -> list[Document]:
    """
    Coordinate all enabled PDF extraction components.
    """

    # Select basic or layout-aware text extraction.
    if config.PDF_USE_LAYOUT:
        text_documents = load_pdf_layout(file_path)
    else:
        text_documents = load_pdf(file_path)

    table_documents: list[Document] = []
    image_documents: list[Document] = []
    ocr_documents: list[Document] = []

    # Extract structured tables when enabled.
    if config.PDF_EXTRACT_TABLES:

        table_documents = load_pdf_tables(file_path)

        # Remove duplicate text inside detected tables.
        # Bounding boxes are available in layout mode.
        if config.PDF_USE_LAYOUT:

            text_documents = remove_table_text(
                text_documents,
                table_documents,
                threshold=config.TABLE_OVERLAP_THRESHOLD
            )

    # Extract embedded images when enabled.
    if config.PDF_EXTRACT_IMAGES:
        image_documents = load_pdf_images(file_path)

    # Apply OCR to pages with insufficient native text.
    if config.PDF_ENABLE_OCR:

        ocr_documents = load_pdf_ocr(file_path)

        # OCR documents replace native text on these pages.
        # This avoids indexing both versions of the same text.
        ocr_pages = {
            document.metadata["page"]
            for document in ocr_documents
        }

        text_documents = [
            document
            for document in text_documents
            if document.metadata.get("page") not in ocr_pages
        ]

    # Combine all extracted content.
    return (
        text_documents
        + table_documents
        + image_documents
        + ocr_documents
    )


def normalize_documents(
    documents: list[Document],
    file_path: Path
) -> list[Document]:
    """
    Standardize metadata and assign deterministic IDs.
    """

    # Calculate a fingerprint of the original file.
    # Stream the file instead of loading it entirely into memory.
    with file_path.open("rb") as file:
        file_hash = hashlib.file_digest(
            file, "sha256"
        ).hexdigest()

    # Identify the source using its resolved path.
    source_path = str(file_path.resolve())

    source_id = str(
        uuid.uuid5(uuid.NAMESPACE_URL, source_path)
    )

    for index, document in enumerate(documents):

        metadata = document.metadata

        # Standardize common metadata fields.
        metadata["source"] = file_path.name
        metadata["file_path"] = source_path
        metadata["file_type"] = file_path.suffix.lower()[1:]

        metadata.setdefault("page", None)
        metadata.setdefault("content_type", "text")
        metadata.setdefault("extraction_method", "native")

        metadata["source_id"] = source_id
        metadata["file_hash"] = file_hash

        # Build a reproducible identity for this document.
        identity = json.dumps(
            {
                "source_id": source_id,
                "file_hash": file_hash,
                "page": metadata["page"],
                "content_type": metadata["content_type"],
                "extraction_method": metadata["extraction_method"],
                "block_number": metadata.get("block_number"),
                "table_number": metadata.get("table_number"),
                "image_number": metadata.get("image_number"),
                "index": index
            },
            sort_keys=True
        )

        # Generate a deterministic UUID.
        document_id = str(
            uuid.uuid5(uuid.NAMESPACE_URL, identity)
        )

        metadata["document_id"] = document_id
        metadata["character_count"] = len(document.page_content)

        # Store the ID in the LangChain Document itself.
        document.id = document_id

    return documents


def load_document(
    file_path: str | Path
) -> list[Document]:
    """
    Automatically select the appropriate document loader.
    """

    # Validate the input file.
    file_path = validate_file(
        file_path,
        SUPPORTED_EXTENSIONS
    )

    extension = file_path.suffix.lower()

    logger.info(
        "document_ingestion_started",
        filename=file_path.name,
        file_type=extension
    )

    try:

        # Dispatch to the appropriate loader.
        if extension == ".pdf":
            documents = load_pdf_document(file_path)

        elif extension == ".docx":
            documents = load_docx(file_path)

        else:
            documents = load_txt(file_path)

        # Apply common metadata and identifiers.
        documents = normalize_documents(
            documents,
            file_path
        )

        logger.info(
            "document_ingestion_completed",
            filename=file_path.name,
            total_documents=len(documents)
        )

        return documents

    except Exception as error:

        logger.error(
            "document_ingestion_failed",
            filename=file_path.name,
            error=str(error)
        )

        raise


def load_directory(
    directory: str | Path,
    recursive: bool = True
) -> list[Document]:
    """
    Load all supported documents from a directory.
    """

    directory = Path(directory)

    # Validate the directory.
    if not directory.is_dir():
        raise NotADirectoryError(
            f"Invalid directory: {directory}"
        )

    # Choose recursive or nonrecursive traversal.
    paths = (
        directory.rglob("*")
        if recursive else directory.iterdir()
    )

    documents: list[Document] = []

    # Sort paths to ensure deterministic processing order.
    for file_path in sorted(paths):

        # Ignore directories and unsupported files.
        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        # Load and combine extracted documents.
        documents.extend(load_document(file_path))

    logger.info(
        "directory_ingestion_completed",
        directory=str(directory),
        total_documents=len(documents)
    )

    return documents

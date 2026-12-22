
import hashlib
import re     #Regular expressions used to identify and normalize page numbers.

from collections import defaultdict   #Automatically initializes missing dictionary keys with a default value.
from copy import deepcopy    #Creates a completely independent copy of documents, including nested metadata.

from langchain_core.documents import Document

from src.core.config import config
from src.core.logger import logger

from src.preprocessing.text_cleaner import clean_text


def get_margin_region(document: Document) -> str | None:
    """
    Determine whether a text block belongs to
    the header or footer region of a page.
    """

    metadata = document.metadata

    # Only process layout-aware text blocks.
    if metadata.get("content_type") != "text":
        return None

    if metadata.get("extraction_method") != "layout":
        return None

    bbox = metadata.get("bbox")
    page_height = metadata.get("page_height")

    # Positional information is required.
    if not bbox or not page_height:
        return None

    _, y0, _, y1 = bbox

    margin = (
        page_height
        * config.HEADER_FOOTER_MARGIN_RATIO
    )

    # Require the complete block to lie in the margin.
    if y1 <= margin:
        return "header"

    if y0 >= page_height - margin:
        return "footer"

    return None


def normalize_margin_text(text: str) -> str:
    """
    Normalize repeated margin text for comparison.

    Standalone page numbers and explicit page labels
    are normalized to a common representation.
    """
    #casefold() performs aggressive case normalization for case-insensitive comparison. It is similar to lower() but handles Unicode characters more comprehensively.
    text = clean_text(text).casefold()

    # Match page labels such as "Page 1" or "Page 2".
    text = re.sub(
        r"\bpage\s+\d+\b",
        "page #",
        text
    )

    # Normalize standalone numeric page numbers.
    if re.fullmatch(r"\d+", text):
        return "#"

    return text


def remove_repeated_margins(
    documents: list[Document]
) -> list[Document]:
    """
    Remove repeated headers and footers while
    preserving ordinary body content.
    """

    # Track the pages containing each margin signature.
    occurrences = defaultdict(set)

    # Track the total page count of each source.
    source_page_counts: dict[str, int] = {}

    for document in documents:

        metadata = document.metadata

        source_id = metadata.get("source_id")
        page = metadata.get("page")
        total_pages = metadata.get("total_pages", 0)

        if not source_id or page is None:
            continue

        # Record the original source page count.
        source_page_counts[source_id] = max(
            source_page_counts.get(source_id, 0),
            total_pages
        )

        region = get_margin_region(document)

        if region is None:
            continue

        normalized_text = normalize_margin_text(
            document.page_content
        )

        if not normalized_text:
            continue

        # Group by source, region and normalized text.
        key = (
            source_id,
            region,
            normalized_text
        )

        occurrences[key].add(page)

    # Identify frequently repeated margin content.
    repeated_keys = set()

    for key, pages in occurrences.items():

        source_id = key[0]

        total_pages = source_page_counts.get(
            source_id, 0
        )

        if not total_pages:
            continue

        repeat_ratio = len(pages) / total_pages

        if (
            len(pages) >= config.HEADER_FOOTER_MIN_PAGES
            and repeat_ratio >= config.HEADER_FOOTER_REPEAT_RATIO
        ):
            repeated_keys.add(key)

    filtered_documents: list[Document] = []

    for document in documents:

        region = get_margin_region(document)

        key = (
            document.metadata.get("source_id"),
            region,
            normalize_margin_text(document.page_content)
        )

        # Remove only matching margin blocks.
        if region is not None and key in repeated_keys:
            continue

        filtered_documents.append(document)

    return filtered_documents


def remove_duplicate_documents(
    documents: list[Document]
) -> list[Document]:
    """
    Remove duplicate extraction records while
    preserving distinct source locations.
    """

    seen = set()
    unique_documents: list[Document] = []

    for document in documents:

        metadata = document.metadata

        # Preserve source and positional information.
        key = (
            metadata.get("source_id"),
            metadata.get("file_hash"),
            metadata.get("page"),
            metadata.get("content_type"),
            metadata.get("extraction_method"),
            tuple(metadata.get("bbox") or []),
            metadata.get("block_number"),
            metadata.get("table_number"),
            metadata.get("image_number"),
            metadata.get("image_hash"),
            document.page_content
        )

        # Skip identical extraction records.
        if key in seen:
            continue

        seen.add(key)
        unique_documents.append(document)

    return unique_documents


def preprocess_documents(
    documents: list[Document]
) -> list[Document]:
    """
    Prepare extracted documents for chunking while
    preserving source metadata and image references.
    """

    logger.info(
        "document_preprocessing_started",
        input_documents=len(documents)
    )

    # Avoid modifying the original extracted documents.
    processed_documents = deepcopy(documents)

    cleaned_documents: list[Document] = []

    for document in processed_documents:

        metadata = document.metadata

        content_type = metadata.get(
            "content_type", "text"
        )

        original_content = document.page_content

        # Apply full cleaning only to ordinary text.
        if content_type == "text":

            document.page_content = clean_text(
                original_content,
                repair_broken_words=config.FIX_BROKEN_WORDS
            )

        else:

            # Preserve Markdown tables and image content.
            document.page_content = original_content.strip()

        # Remove empty text and table documents.
        # Preserve image references for multimodal processing.
        if (
            not document.page_content.strip()
            and content_type != "image"
        ):
            continue

        # Record preprocessing information.
        metadata["original_character_count"] = len(
            original_content
        )

        metadata["character_count"] = len(
            document.page_content
        )

        metadata["preprocessed"] = True

        # Identify the processed content.
        metadata["content_hash"] = hashlib.sha256(
            document.page_content.encode("utf-8")
        ).hexdigest()

        # Empty image references are not ready for
        # the text embedding pipeline.
        metadata["text_embedding_ready"] = bool(
            document.page_content.strip()
        )

        cleaned_documents.append(document)

    # Remove frequently repeated margin content.
    if config.REMOVE_HEADERS_FOOTERS:

        cleaned_documents = remove_repeated_margins(
            cleaned_documents
        )

    # Remove duplicate extraction records.
    if config.REMOVE_DUPLICATE_DOCUMENTS:

        cleaned_documents = remove_duplicate_documents(
            cleaned_documents
        )

    logger.info(
        "document_preprocessing_completed",
        input_documents=len(documents),
        output_documents=len(cleaned_documents),
        removed_documents=(
            len(documents) - len(cleaned_documents)
        )
    )

    return cleaned_documents

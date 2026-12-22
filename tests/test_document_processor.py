
from langchain_core.documents import Document

from src.core.config import config

from src.preprocessing.document_processor import (
    preprocess_documents,
    remove_duplicate_documents,
    remove_repeated_margins
)


def test_preprocess_text_document():
    """Verify text cleaning and metadata updates."""

    document = Document(
        page_content="  Hello   World  ",
        metadata={"content_type": "text"}
    )

    result = preprocess_documents([document])

    assert len(result) == 1
    assert result[0].page_content == "Hello World"

    assert result[0].metadata["preprocessed"] is True
    assert result[0].metadata["text_embedding_ready"] is True
    assert result[0].metadata["character_count"] == 11


def test_empty_text_removed():
    """Verify empty text filtering."""

    document = Document(
        page_content="   ",
        metadata={"content_type": "text"}
    )

    assert preprocess_documents([document]) == []


def test_empty_image_preserved():
    """Verify preservation of image references."""

    document = Document(
        page_content="",
        metadata={
            "content_type": "image",
            "image_path": "sample.png"
        }
    )

    result = preprocess_documents([document])

    assert len(result) == 1

    assert (
        result[0].metadata["text_embedding_ready"]
        is False
    )


def test_table_preserved():
    """Verify preservation of Markdown formatting."""

    table = (
        "| Company | Revenue |\n"
        "|---------|---------|\n"
        "| TCS     | 500     |"
    )

    document = Document(
        page_content=table,
        metadata={"content_type": "table"}
    )

    result = preprocess_documents([document])

    assert result[0].page_content == table


def test_duplicate_documents():
    """Verify removal of identical extraction records."""

    first = Document(
        page_content="Sample text",
        metadata={
            "source_id": "source-1",
            "page": 1
        }
    )

    second = Document(
        page_content="Sample text",
        metadata={
            "source_id": "source-1",
            "page": 1
        }
    )

    result = remove_duplicate_documents(
        [first, second]
    )

    assert len(result) == 1


def test_different_sources_preserved():
    """Verify that different sources are retained."""

    first = Document(
        page_content="Same content",
        metadata={"source_id": "source-1"}
    )

    second = Document(
        page_content="Same content",
        metadata={"source_id": "source-2"}
    )

    result = remove_duplicate_documents(
        [first, second]
    )

    assert len(result) == 2


def test_original_document_unchanged():
    """Verify that preprocessing does not mutate input."""

    document = Document(
        page_content="  Hello   World  "
    )

    preprocess_documents([document])

    assert document.page_content == (
        "  Hello   World  "
    )


def test_repeated_headers_removed(monkeypatch):
    """Verify position-aware header removal."""

    monkeypatch.setattr(
        config, "HEADER_FOOTER_MIN_PAGES", 3
    )

    monkeypatch.setattr(
        config, "HEADER_FOOTER_REPEAT_RATIO", 0.6
    )

    monkeypatch.setattr(
        config, "HEADER_FOOTER_MARGIN_RATIO", 0.08
    )

    documents = []

    # Generate repeated headers and unique body text.
    for page in range(1, 4):

        metadata = {
            "source_id": "source-1",
            "page": page,
            "total_pages": 3,
            "page_height": 800,
            "content_type": "text",
            "extraction_method": "layout"
        }

        documents.append(
            Document(
                page_content="Research Journal",
                metadata={
                    **metadata,
                    "bbox": [50, 10, 300, 30]
                }
            )
        )

        documents.append(
            Document(
                page_content=f"Body content {page}",
                metadata={
                    **metadata,
                    "bbox": [50, 150, 400, 200]
                }
            )
        )

    result = remove_repeated_margins(documents)

    assert len(result) == 3

    assert all(
        document.page_content.startswith("Body")
        for document in result
    )

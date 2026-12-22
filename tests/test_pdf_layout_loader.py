
import pymupdf
import pytest

from src.ingestion.pdf_layout_loader import load_pdf_layout


def test_load_pdf_loader(tmp_path):
    """Verify block-level extraction and metadata."""

    file_path = tmp_path / "sample.pdf"

    # Generate a PDF containing formatted text.
    with pymupdf.open() as pdf:

        page = pdf.new_page()

        # Insert a heading.
        page.insert_text(
            (72, 72),
            "Introduction to RAG",
            fontsize=20
        )

        # Insert body text at a different position.
        page.insert_text(
            (72, 150),
            "RAG combines retrieval and generation.",
            fontsize=11
        )

        pdf.save(file_path)

    # Extract layout-aware documents.
    documents = load_pdf_layout(file_path)

    assert len(documents) >= 2

    # Verify heading extraction.
    heading = next(
        document for document in documents
        if "Introduction to RAG" in document.page_content
    )

    assert heading.metadata["page"] == 1
    assert heading.metadata["content_type"] == "text"
    assert heading.metadata["avg_font_size"] == pytest.approx(20)
    assert len(heading.metadata["bbox"]) == 4


def test_empty_pdf_layout(tmp_path):
    """Verify that blank pages produce no text blocks."""

    file_path = tmp_path / "empty.pdf"

    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(file_path)

    assert load_pdf_layout(file_path) == []


def test_missing_pdf_layout(tmp_path):
    """Verify missing-file handling."""

    with pytest.raises(FileNotFoundError):
        load_pdf_layout(tmp_path / "missing.pdf")


def test_invalid_layout_file_type(tmp_path):
    """Verify unsupported file extension handling."""

    file_path = tmp_path / "sample.txt"
    file_path.write_text("Sample text")

    with pytest.raises(ValueError):
        load_pdf_layout(file_path)

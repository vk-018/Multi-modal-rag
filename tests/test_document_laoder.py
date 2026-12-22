
import pymupdf
import pytest

from docx import Document as DocxDocument
from langchain_core.documents import Document

from src.core.config import config

from src.ingestion.document_loader import (
    load_document,
    load_directory,
    remove_table_text
)


def test_load_txt_document(tmp_path):
    """Verify TXT dispatch and standardized metadata."""

    file_path = tmp_path / "sample.txt"
    file_path.write_text(
        "Retrieval Augmented Generation",
        encoding="utf-8"
    )

    documents = load_document(file_path)

    assert len(documents) == 1

    metadata = documents[0].metadata

    assert metadata["file_type"] == "txt"
    assert metadata["content_type"] == "text"
    assert metadata["page"] is None
    assert "source_id" in metadata
    assert "document_id" in metadata
    assert "file_hash" in metadata
    assert documents[0].id == metadata["document_id"]


def test_load_docx_document(tmp_path):
    """Verify DOCX dispatch."""

    file_path = tmp_path / "sample.docx"

    docx = DocxDocument()
    docx.add_paragraph("Introduction to RAG")
    docx.save(file_path)

    documents = load_document(file_path)

    assert len(documents) == 1
    assert documents[0].metadata["file_type"] == "docx"


def test_load_pdf_document(tmp_path, monkeypatch):
    """Verify PDF dispatch using layout extraction."""

    # Disable unrelated components for this test.
    monkeypatch.setattr(config, "PDF_USE_LAYOUT", True)
    monkeypatch.setattr(config, "PDF_EXTRACT_TABLES", False)
    monkeypatch.setattr(config, "PDF_EXTRACT_IMAGES", False)
    monkeypatch.setattr(config, "PDF_ENABLE_OCR", False)

    file_path = tmp_path / "sample.pdf"

    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_text(
            (72, 72),
            "Introduction to RAG"
        )

        pdf.save(file_path)

    documents = load_document(file_path)

    assert len(documents) >= 1
    assert documents[0].metadata["file_type"] == "pdf"
    assert documents[0].metadata["page"] == 1


def test_deterministic_document_id(tmp_path):
    """Verify stable IDs for unchanged files."""

    file_path = tmp_path / "sample.txt"
    file_path.write_text("Sample content")

    first = load_document(file_path)
    second = load_document(file_path)

    assert first[0].id == second[0].id


def test_modified_file_id(tmp_path):
    """Verify that modified content generates a new ID."""

    file_path = tmp_path / "sample.txt"

    file_path.write_text("Original content")
    first = load_document(file_path)

    file_path.write_text("Updated content")
    second = load_document(file_path)

    assert first[0].id != second[0].id

    # The original file location remains unchanged.
    assert (
        first[0].metadata["source_id"]
        == second[0].metadata["source_id"]
    )


def test_remove_table_text():
    """Verify removal of overlapping text blocks."""

    inside = Document(
        page_content="Duplicate table content",
        metadata={
            "page": 1,
            "bbox": [20, 20, 80, 40]
        }
    )

    outside = Document(
        page_content="Independent paragraph",
        metadata={
            "page": 1,
            "bbox": [150, 150, 200, 180]
        }
    )

    table = Document(
        page_content="Markdown table",
        metadata={
            "page": 1,
            "bbox": [10, 10, 100, 100]
        }
    )

    result = remove_table_text(
        [inside, outside],
        [table]
    )

    assert result == [outside]


def test_load_directory(tmp_path):
    """Verify recursive loading of supported files."""

    # Create a supported file.
    (tmp_path / "first.txt").write_text("First document")

    # Create an unsupported file.
    (tmp_path / "ignored.csv").write_text("name,age")

    # Create a nested supported file.
    nested = tmp_path / "nested"
    nested.mkdir()

    (nested / "second.txt").write_text("Second document")

    documents = load_directory(
        tmp_path,
        recursive=True
    )

    assert len(documents) == 2


def test_unsupported_document(tmp_path):
    """Verify rejection of unsupported formats."""

    file_path = tmp_path / "sample.csv"
    file_path.write_text("name,age")

    with pytest.raises(ValueError):
        load_document(file_path)

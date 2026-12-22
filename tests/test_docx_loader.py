
import pytest
from docx import Document as DocxDocument

from src.ingestion.docx_loader import load_docx


def test_load_docx(tmp_path):
    """Verify DOCX extraction and metadata."""

    # Generate a temporary Word document.
    file_path = tmp_path / "sample.docx"

    docx = DocxDocument()

    docx.add_heading("Introduction to RAG", level=1)
    docx.add_paragraph("RAG combines retrieval and generation.")

    docx.save(file_path)

    # Execute the loader.
    documents = load_docx(file_path)

    # Verify extracted content.
    assert len(documents) == 1
    assert "Introduction to RAG" in documents[0].page_content

    # Verify metadata.
    assert documents[0].metadata["file_type"] == "docx"
    assert documents[0].metadata["paragraph_count"] == 2


def test_empty_docx(tmp_path):
    """Verify handling of empty Word documents."""

    file_path = tmp_path / "empty.docx"

    # Create an empty Word document.
    DocxDocument().save(file_path)

    assert load_docx(file_path) == []


def test_missing_docx(tmp_path):
    """Verify missing-file handling."""

    with pytest.raises(FileNotFoundError):
        load_docx(tmp_path / "missing.docx")


def test_invalid_docx_type(tmp_path):
    """Verify rejection of unsupported extensions."""

    file_path = tmp_path / "sample.txt"
    file_path.write_text("Sample text")

    with pytest.raises(ValueError):
        load_docx(file_path)


import pytest

from src.ingestion.txt_loader import load_txt


def test_load_txt(tmp_path):
    """Verify text extraction and metadata."""

    # Create a temporary text file.
    file_path = tmp_path / "sample.txt"

    file_path.write_text(
        "Retrieval Augmented Generation\nVector Database",
        encoding="utf-8"
    )

    # Execute the loader.
    documents = load_txt(file_path)

    # Verify extracted content.
    assert len(documents) == 1
    assert "Vector Database" in documents[0].page_content

    # Verify metadata.
    assert documents[0].metadata["file_type"] == "txt"
    assert documents[0].metadata["line_count"] == 2


def test_empty_txt(tmp_path):
    """Verify handling of empty text files."""

    file_path = tmp_path / "empty.txt"
    file_path.write_text("")

    assert load_txt(file_path) == []


def test_missing_txt(tmp_path):
    """Verify missing-file handling."""

    with pytest.raises(FileNotFoundError):
        load_txt(tmp_path / "missing.txt")


def test_invalid_txt_type(tmp_path):
    """Verify rejection of unsupported extensions."""

    file_path = tmp_path / "sample.csv"
    file_path.write_text("name,age")

    with pytest.raises(ValueError):
        load_txt(file_path)

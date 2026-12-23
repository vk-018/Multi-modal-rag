import pytest
import pymupdf

from src.pipeline import run_ingestion_pipeline


def test_pdf_ingestion_pipeline(tmp_path):

    # Create a temporary PDF.
    file_path = tmp_path / "sample.pdf"

    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_text(
            (72, 150),
            "Retrieval Augmented Generation improves "
            "language model responses."
        )

        pdf.save(file_path)

    # Execute the complete pipeline.
    chunks = run_ingestion_pipeline(
        file_path,
        strategy="token_recursive"
    )

    assert len(chunks) > 0

    assert any(
        "Retrieval Augmented Generation"
        in chunk.page_content
        for chunk in chunks
    )

    for chunk in chunks:

        assert chunk.metadata["source"] == "sample.pdf"

        assert chunk.metadata["page"] == 1

        assert "chunk_id" in chunk.metadata

        assert "chunking_strategy" in chunk.metadata

        assert "global_chunk_index" in chunk.metadata


def test_txt_ingestion_pipeline(tmp_path):

    file_path = tmp_path / "sample.txt"

    file_path.write_text(
        "Machine learning enables computers "
        "to learn from data.",
        encoding="utf-8"
    )

    chunks = run_ingestion_pipeline(file_path)

    assert len(chunks) > 0

    assert any(
        "Machine learning" in chunk.page_content
        for chunk in chunks
    )

    for chunk in chunks:

        assert "chunk_id" in chunk.metadata


def test_pipeline_missing_file(tmp_path):

    file_path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):

        run_ingestion_pipeline(file_path)


def test_pipeline_unsupported_extension(tmp_path):

    file_path = tmp_path / "sample.xyz"

    file_path.write_text(
        "Unsupported document",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):

        run_ingestion_pipeline(file_path)
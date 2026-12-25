from unittest.mock import Mock

import numpy as np
import pytest
import pymupdf

from langchain_core.documents import Document

from src.pipeline import run_embedding_pipeline

from src.embeddings import (
    DocumentEmbedder,
    EmbeddingRecord
)


@pytest.fixture
def sample_pdf(tmp_path):
    """
    Generate a temporary PDF containing known text.
    """

    file_path = tmp_path / "sample.pdf"

    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_text(
            (72, 150),
            "Machine learning allows computers "
            "to learn from data."
        )

        pdf.save(file_path)

    return file_path


@pytest.fixture
def mock_embedder():

    embedder = Mock(
        spec=DocumentEmbedder
    )

    def generate_records(documents):

        records = []

        for document in documents:

            modality = (
                "image"
                if document.metadata.get(
                    "content_type"
                ) == "image"
                else "text"
            )

            dimension = (
                512 if modality == "image" else 384
            )

            vector = np.zeros(
                dimension,
                dtype=np.float32
            )

            vector[0] = 1.0

            record = EmbeddingRecord.from_document(
                document=document,
                vector=vector,
                modality=modality,
                model_name=f"mock-{modality}-model",
                normalized=True
            )

            records.append(record)

        return records

    embedder.embed_documents.side_effect = (
        generate_records
    )

    return embedder


def test_pdf_embedding_pipeline(
    sample_pdf,
    mock_embedder
):

    records = run_embedding_pipeline(
        sample_pdf,
        embedder=mock_embedder
    )

    assert len(records) > 0

    assert any(
        "Machine learning" in record.content
        for record in records
    )

    assert all(
        record.dimension == 384
        for record in records
    )

    assert all(
        record.chunk_id
        for record in records
    )

    mock_embedder.embed_documents.assert_called_once()


def test_txt_embedding_pipeline(
    tmp_path,
    mock_embedder
):

    file_path = tmp_path / "sample.txt"

    file_path.write_text(
        "Artificial intelligence is a field "
        "of computer science.",
        encoding="utf-8"
    )

    records = run_embedding_pipeline(
        file_path,
        embedder=mock_embedder
    )

    assert len(records) > 0

    assert any(
        "Artificial intelligence" in record.content
        for record in records
    )


def test_pipeline_metadata(
    sample_pdf,
    mock_embedder
):

    records = run_embedding_pipeline(
        sample_pdf,
        embedder=mock_embedder
    )

    for record in records:

        assert record.metadata["source"] == "sample.pdf"

        assert record.metadata["page"] == 1

        assert record.metadata["chunk_id"] == record.chunk_id

        assert record.modality == "text"


def test_pipeline_unique_ids(
    sample_pdf,
    mock_embedder
):

    records = run_embedding_pipeline(
        sample_pdf,
        embedder=mock_embedder
    )

    chunk_ids = [
        record.chunk_id
        for record in records
    ]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_missing_file(
    tmp_path,
    mock_embedder
):

    with pytest.raises(FileNotFoundError):

        run_embedding_pipeline(
            tmp_path / "missing.pdf",
            embedder=mock_embedder
        )

    mock_embedder.embed_documents.assert_not_called()


def test_unsupported_file(
    tmp_path,
    mock_embedder
):

    file_path = tmp_path / "sample.xyz"

    file_path.write_text(
        "Unsupported file",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):

        run_embedding_pipeline(
            file_path,
            embedder=mock_embedder
        )

    mock_embedder.embed_documents.assert_not_called()


def test_embedding_failure(
    sample_pdf,
    mock_embedder
):

    mock_embedder.embed_documents.side_effect = (
        RuntimeError("Model inference failed")
    )

    with pytest.raises(
        RuntimeError,
        match="Model inference failed"
    ):

        run_embedding_pipeline(
            sample_pdf,
            embedder=mock_embedder
        )


def test_embedding_count_mismatch(
    sample_pdf,
    mock_embedder
):

    mock_embedder.embed_documents.side_effect = None

    mock_embedder.embed_documents.return_value = []

    with pytest.raises(
        RuntimeError,
        match="Embedding count"
    ):

        run_embedding_pipeline(
            sample_pdf,
            embedder=mock_embedder
        )


def test_embedding_identity_mismatch(
    sample_pdf,
    mock_embedder
):

    original_generator = (
        mock_embedder.embed_documents.side_effect
    )

    def generate_incorrect_records(documents):

        records = original_generator(documents)

        records[0].chunk_id = "incorrect_id"

        return records

    mock_embedder.embed_documents.side_effect = (
        generate_incorrect_records
    )

    with pytest.raises(
        RuntimeError,
        match="do not match input chunks"
    ):

        run_embedding_pipeline(
            sample_pdf,
            embedder=mock_embedder
        )


def test_empty_pipeline(
    monkeypatch,
    mock_embedder
):

    monkeypatch.setattr(
        "src.pipeline.embedding_pipeline.run_ingestion_pipeline",
        lambda **kwargs: []
    )

    records = run_embedding_pipeline(
        "sample.pdf",
        embedder=mock_embedder
    )

    assert records == []

    mock_embedder.embed_documents.assert_not_called()
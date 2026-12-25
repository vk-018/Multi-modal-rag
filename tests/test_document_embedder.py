from unittest.mock import Mock

import numpy as np
import pytest

from PIL import Image

from langchain_core.documents import Document

from src.embeddings import (
    DocumentEmbedder,
    TextEmbedder,
    ImageEmbedder
)


@pytest.fixture
def mock_text_embedder():

    embedder = Mock(spec=TextEmbedder)

    embedder.dimension = 384

    embedder.model_name = "mock-text-model"

    embedder.normalize = True

    vector = np.zeros(
        384,
        dtype=np.float32
    )

    vector[0] = 1.0

    embedder.embed_documents.side_effect = (
        lambda texts: np.tile(
            vector,
            (len(texts), 1)
        )
    )

    embedder.embed_query.return_value = vector

    return embedder


@pytest.fixture
def mock_image_embedder():

    embedder = Mock(spec=ImageEmbedder)

    embedder.dimension = 512

    embedder.model_name = "mock-image-model"

    embedder.normalize = True

    vector = np.zeros(
        512,
        dtype=np.float32
    )

    vector[0] = 1.0

    embedder.embed_images.side_effect = (
        lambda paths: np.tile(
            vector,
            (len(paths), 1)
        )
    )

    embedder.embed_query.return_value = vector

    return embedder


@pytest.fixture
def document_embedder(
    mock_text_embedder,
    mock_image_embedder
):

    return DocumentEmbedder(
        text_embedder=mock_text_embedder,
        image_embedder=mock_image_embedder
    )


@pytest.fixture
def sample_documents(tmp_path):

    image_path = tmp_path / "sample.png"

    Image.new(
        "RGB",
        (224, 224),
        color="red"
    ).save(image_path)

    return [

        Document(
            page_content="Machine learning",
            metadata={
                "chunk_id": "chunk_001",
                "content_type": "text",
                "source": "sample.pdf",
                "page": 1
            }
        ),

        Document(
            page_content="",
            metadata={
                "chunk_id": "chunk_002",
                "content_type": "image",
                "image_path": str(image_path),
                "source": "sample.pdf",
                "page": 2
            }
        ),

        Document(
            page_content="| Model | Accuracy |",
            metadata={
                "chunk_id": "chunk_003",
                "content_type": "table",
                "source": "sample.pdf",
                "page": 3
            }
        ),

        Document(
            page_content="Extracted OCR text",
            metadata={
                "chunk_id": "chunk_004",
                "content_type": "ocr",
                "source": "sample.pdf",
                "page": 4
            }
        )
    ]


def test_multimodal_embeddings(
    document_embedder,
    sample_documents
):

    records = document_embedder.embed_documents(
        sample_documents
    )

    assert len(records) == 4

    assert [
        record.dimension
        for record in records
    ] == [384, 512, 384, 384]

    assert [
        record.modality
        for record in records
    ] == ["text", "image", "text", "text"]


def test_document_ordering(
    document_embedder,
    sample_documents
):

    records = document_embedder.embed_documents(
        sample_documents
    )

    assert [
        record.chunk_id
        for record in records
    ] == [
        document.metadata["chunk_id"]
        for document in sample_documents
    ]


def test_correct_model_routing(
    document_embedder,
    sample_documents,
    mock_text_embedder,
    mock_image_embedder
):

    document_embedder.embed_documents(
        sample_documents
    )

    mock_text_embedder.embed_documents.assert_called_once_with(
        [
            "Machine learning",
            "| Model | Accuracy |",
            "Extracted OCR text"
        ]
    )

    mock_image_embedder.embed_images.assert_called_once_with(
        [
            sample_documents[1].metadata["image_path"]
        ]
    )


def test_metadata_preservation(
    document_embedder,
    sample_documents
):

    records = document_embedder.embed_documents(
        sample_documents
    )

    for document, record in zip(
        sample_documents,
        records,
        strict=True
    ):

        assert record.metadata == document.metadata

        assert record.content == document.page_content


def test_empty_documents(
    document_embedder,
    mock_text_embedder,
    mock_image_embedder
):

    assert document_embedder.embed_documents([]) == []

    mock_text_embedder.embed_documents.assert_not_called()

    mock_image_embedder.embed_images.assert_not_called()


def test_text_only_documents(
    document_embedder,
    sample_documents,
    mock_image_embedder
):

    records = document_embedder.embed_documents([
        sample_documents[0]
    ])

    assert len(records) == 1

    assert records[0].modality == "text"

    mock_image_embedder.embed_images.assert_not_called()


def test_image_only_documents(
    document_embedder,
    sample_documents,
    mock_text_embedder
):

    records = document_embedder.embed_documents([
        sample_documents[1]
    ])

    assert len(records) == 1

    assert records[0].modality == "image"

    mock_text_embedder.embed_documents.assert_not_called()


def test_duplicate_chunk_ids(
    document_embedder,
    sample_documents
):

    document = sample_documents[0]

    with pytest.raises(ValueError):

        document_embedder.embed_documents([
            document,
            document
        ])


def test_missing_chunk_id(document_embedder):

    document = Document(
        page_content="Sample text"
    )

    with pytest.raises(ValueError):

        document_embedder.embed_documents([
            document
        ])


def test_unsupported_content_type(
    document_embedder
):

    document = Document(
        page_content="Sample content",
        metadata={
            "chunk_id": "audio_001",
            "content_type": "audio"
        }
    )

    with pytest.raises(ValueError):

        document_embedder.embed_documents([
            document
        ])


def test_missing_image_path(document_embedder):

    document = Document(
        page_content="",
        metadata={
            "chunk_id": "image_001",
            "content_type": "image"
        }
    )

    with pytest.raises(ValueError):

        document_embedder.embed_documents([
            document
        ])


def test_missing_image_file(
    document_embedder,
    tmp_path
):

    document = Document(
        page_content="",
        metadata={
            "chunk_id": "image_001",
            "content_type": "image",
            "image_path": str(
                tmp_path / "missing.png"
            )
        }
    )

    with pytest.raises(FileNotFoundError):

        document_embedder.embed_documents([
            document
        ])


def test_empty_text(document_embedder):

    document = Document(
        page_content="   ",
        metadata={
            "chunk_id": "text_001",
            "content_type": "text"
        }
    )

    with pytest.raises(ValueError):

        document_embedder.embed_documents([
            document
        ])


def test_embedding_count_mismatch(
    document_embedder,
    sample_documents,
    mock_text_embedder
):

    mock_text_embedder.embed_documents.side_effect = None

    mock_text_embedder.embed_documents.return_value = (
        np.empty(
            (0, 384),
            dtype=np.float32
        )
    )

    with pytest.raises(ValueError):

        document_embedder.embed_documents([
            sample_documents[0]
        ])


def test_multimodal_query(document_embedder):

    embeddings = document_embedder.embed_query(
        "Machine learning"
    )

    assert embeddings["text"].shape == (384,)

    assert embeddings["image"].shape == (512,)


def test_text_only_query(
    document_embedder,
    mock_image_embedder
):

    embeddings = document_embedder.embed_query(
        "Machine learning",
        modalities=("text",)
    )

    assert set(embeddings) == {"text"}

    mock_image_embedder.embed_query.assert_not_called()


def test_invalid_query_modality(
    document_embedder
):

    with pytest.raises(ValueError):

        document_embedder.embed_query(
            "Sample query",
            modalities=("audio",)
        )


def test_empty_query(document_embedder):

    with pytest.raises(ValueError):

        document_embedder.embed_query("   ")
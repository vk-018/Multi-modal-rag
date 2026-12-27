import numpy as np
import pytest

from unittest.mock import patch

from src.embeddings import EmbeddingRecord

from src.pipeline.indexing_pipeline import (
    run_indexing_pipeline,
    prepare_indexing_records
)

from src.vectorstore import (
    QdrantStore,
    CollectionSpec,
    qdrant_session
)


@pytest.fixture
def sample_file(tmp_path):

    file = tmp_path / "sample.txt"

    file.write_text(
        "Retrieval Augmented Generation"
    )

    return file


@pytest.fixture
def store():

    with qdrant_session(
        mode="memory"
    ) as client:

        vector_store = QdrantStore(
            client=client,

            mode="memory",

            text_spec=CollectionSpec(
                name="test_text",
                dimension=3,
                modality="text",
                model_name="test-text-model"
            ),

            image_spec=CollectionSpec(
                name="test_image",
                dimension=4,
                modality="image",
                model_name="test-image-model"
            )
        )

        vector_store.ensure_collections()

        yield vector_store


def create_record(
    chunk_id="chunk_001",
    content="Machine learning",
    modality="text"
):

    if modality == "text":

        vector = np.array(
            [1.0, 0.0, 0.0]
        )

        model_name = "test-text-model"

    else:

        vector = np.array(
            [1.0, 0.0, 0.0, 0.0]
        )

        model_name = "test-image-model"

    return EmbeddingRecord(
        chunk_id=chunk_id,

        vector=vector,

        content=content,

        metadata={
            "document_id": "original_id",
            "source": "sample.txt",
            "page": 1,
            "content_type": modality
        },

        modality=modality,

        model_name=model_name,

        normalized=True
    )


@pytest.fixture
def mock_embedding_pipeline():

    with patch(
        "src.pipeline.indexing_pipeline."
        "run_embedding_pipeline"
    ) as mocked:

        mocked.return_value = [
            create_record()
        ]

        yield mocked


def test_prepare_indexing_records():

    original = create_record()

    records = prepare_indexing_records(
        records=[original],
        document_id="document_001",
        file_hash="hash_001"
    )

    record = records[0]

    assert record.metadata["document_id"] == (
        "document_001"
    )

    assert record.metadata["file_hash"] == (
        "hash_001"
    )

    assert record.metadata["original_chunk_id"] == (
        original.chunk_id
    )

    assert record.metadata["chunk_id"] == (
        record.chunk_id
    )

    assert np.array_equal(
        record.vector,
        original.vector
    )


def test_original_record_not_modified():

    original = create_record()

    prepare_indexing_records(
        records=[original],
        document_id="document_001",
        file_hash="hash_001"
    )

    assert original.metadata["document_id"] == (
        "original_id"
    )

    assert original.chunk_id == "chunk_001"

def test_index_new_document(
    sample_file,
    store,
    mock_embedding_pipeline
):

    result = run_indexing_pipeline(
        file_path=sample_file,
        vector_store=store
    )

    assert result.operation == "indexed"

    assert result.total_records == 1

    assert result.text_records == 1

    assert result.image_records == 0

    assert store.count("text") == 1


def test_multimodal_indexing(
    sample_file,
    store,
    mock_embedding_pipeline
):

    mock_embedding_pipeline.return_value = [

        create_record(
            chunk_id="text_001"
        ),

        create_record(
            chunk_id="image_001",
            content="",
            modality="image"
        )
    ]

    result = run_indexing_pipeline(
        file_path=sample_file,
        vector_store=store
    )

    assert result.total_records == 2

    assert result.text_records == 1

    assert result.image_records == 1

    assert store.count("text") == 1

    assert store.count("image") == 1


def test_repeated_indexing(
    sample_file,
    store,
    mock_embedding_pipeline
):

    first = run_indexing_pipeline(
        file_path=sample_file,
        vector_store=store
    )

    second = run_indexing_pipeline(
        file_path=sample_file,
        vector_store=store
    )

    assert first.operation == "indexed"

    assert second.operation == "replaced"

    assert first.document_id == (
        second.document_id
    )

    assert store.count("text") == 1


def test_explicit_document_identity(
    sample_file,
    store,
    mock_embedding_pipeline
):

    result = run_indexing_pipeline(
        file_path=sample_file,

        vector_store=store,

        document_id="custom_document"
    )

    assert result.document_id == (
        "custom_document"
    )

    assert store.count(
        modality="text",
        filters={
            "document_id": "custom_document"
        }
    ) == 1


def test_independent_document_ids(
    sample_file,
    store,
    mock_embedding_pipeline
):

    run_indexing_pipeline(
        file_path=sample_file,
        vector_store=store,
        document_id="document_A"
    )

    run_indexing_pipeline(
        file_path=sample_file,
        vector_store=store,
        document_id="document_B"
    )

    # Identical original chunk IDs should not
    # cause cross-document overwrites.
    assert store.count("text") == 2
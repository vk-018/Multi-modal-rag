import numpy as np
import pytest

from src.embeddings import EmbeddingRecord

from src.vectorstore import (
    QdrantStore,
    CollectionSpec,
    qdrant_session
)


@pytest.fixture
def text_spec():

    return CollectionSpec(
        name="test_text",
        dimension=3,
        modality="text",
        model_name="test-text-model"
    )


@pytest.fixture
def image_spec():

    return CollectionSpec(
        name="test_image",
        dimension=4,
        modality="image",
        model_name="test-image-model"
    )


@pytest.fixture
def record():

    return EmbeddingRecord(
        chunk_id="persistent_chunk",

        vector=np.array(
            [1.0, 0.0, 0.0]
        ),

        content="Persistent content",

        metadata={
            "document_id": "document_001",
            "source": "sample.pdf",
            "page": 1,
            "content_type": "text"
        },

        modality="text",

        model_name="test-text-model",

        normalized=True
    )


def test_vector_persistence(
    tmp_path,
    text_spec,
    image_spec,
    record
):

    database_path = str(
        tmp_path / "qdrant"
    )

    with qdrant_session(
        mode="local",
        path=database_path
    ) as client:

        store = QdrantStore(
            client=client,
            text_spec=text_spec,
            image_spec=image_spec,
            mode="local"
        )

        store.upsert([record])

        assert store.count("text") == 1

    # Reopen the same persistent database.
    with qdrant_session(
        mode="local",
        path=database_path
    ) as client:

        store = QdrantStore(
            client=client,
            text_spec=text_spec,
            image_spec=image_spec,
            mode="local"
        )

        assert store.count("text") == 1

        results = store.search(
            query_vector=record.vector,
            modality="text",
            model_name=record.model_name
        )

        assert len(results) == 1

        assert results[0].chunk_id == (
            record.chunk_id
        )

        assert results[0].content == (
            record.content
        )

        assert results[0].metadata == (
            record.metadata
        )

        assert results[0].score == pytest.approx(
            1.0
        )


def test_deletion_persistence(
    tmp_path,
    text_spec,
    image_spec,
    record
):

    database_path = str(
        tmp_path / "qdrant"
    )

    with qdrant_session(
        mode="local",
        path=database_path
    ) as client:

        store = QdrantStore(
            client=client,
            text_spec=text_spec,
            image_spec=image_spec,
            mode="local"
        )

        store.upsert([record])

        store.delete_document(
            "document_001"
        )

        assert store.count("text") == 0

    with qdrant_session(
        mode="local",
        path=database_path
    ) as client:

        store = QdrantStore(
            client=client,
            text_spec=text_spec,
            image_spec=image_spec,
            mode="local"
        )

        assert store.count("text") == 0


def test_memory_database_not_persistent(
    text_spec,
    image_spec,
    record
):

    with qdrant_session(
        mode="memory"
    ) as client:

        store = QdrantStore(
            client=client,
            text_spec=text_spec,
            image_spec=image_spec,
            mode="memory"
        )

        store.upsert([record])

        assert store.count("text") == 1

    with qdrant_session(
        mode="memory"
    ) as client:

        store = QdrantStore(
            client=client,
            text_spec=text_spec,
            image_spec=image_spec,
            mode="memory"
        )

        store.ensure_collections()

        assert store.count("text") == 0


def test_session_closes_after_exception(
    tmp_path
):

    database_path = str(
        tmp_path / "qdrant"
    )

    with pytest.raises(RuntimeError):

        with qdrant_session(
            mode="local",
            path=database_path
        ):

            raise RuntimeError(
                "Simulated application failure"
            )

    # Reopening successfully verifies that
    # the previous storage lock was released.
    with qdrant_session(
        mode="local",
        path=database_path
    ) as client:

        assert client is not None
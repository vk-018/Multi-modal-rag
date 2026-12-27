import uuid

import numpy as np
import pytest

from qdrant_client.models import PointStruct

from src.embeddings import EmbeddingRecord

from src.vectorstore import (
    QdrantStore,
    CollectionSpec,
    create_qdrant_client
)

from src.vectorstore.vector_store_utils import (
    generate_point_id,
    validate_vector
)
from unittest.mock import patch

@pytest.fixture
def store():

    client = create_qdrant_client(
        mode="memory"
    )

    try:

        vector_store = QdrantStore(
            client=client,
            batch_size=2,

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

    finally:

        client.close()


def create_text_record(
    chunk_id="text_001",
    vector=None,
    content="Machine learning",
    model_name="test-text-model"
):

    if vector is None:

        vector = [1.0, 0.0, 0.0]

    return EmbeddingRecord(
        chunk_id=chunk_id,
        vector=np.array(vector),
        content=content,
        metadata={
            "source": "sample.pdf",
            "page": 1,
            "document_id": "document_001",
            "content_type": "text"
        },
        modality="text",
        model_name=model_name,
        normalized=True
    )


def create_image_record():

    return EmbeddingRecord(
        chunk_id="image_001",
        vector=np.array(
            [1.0, 0.0, 0.0, 0.0]
        ),
        content="",
        metadata={
            "source": "sample.pdf",
            "page": 2,
            "content_type": "image",
            "image_path": "storage/images/sample.png"
        },
        modality="image",
        model_name="test-image-model",
        normalized=True
    )


def test_deterministic_point_id():

    first = generate_point_id("chunk_001")

    second = generate_point_id("chunk_001")

    assert first == second


def test_valid_uuid():

    point_id = generate_point_id("chunk_001")

    assert uuid.UUID(point_id).version == 5


def test_different_point_ids():

    assert (
        generate_point_id("chunk_001")
        != generate_point_id("chunk_002")
    )


def test_empty_chunk_id():

    with pytest.raises(ValueError):

        generate_point_id("")


def test_validate_vector():

    vector = validate_vector(
        np.array([1.0, 0.0, 0.0]),
        expected_dimension=3,
        normalized=True
    )

    assert vector.shape == (3,)

    assert vector.dtype == np.float32


def test_record_to_point(store):

    record = create_text_record()

    point = store.record_to_point(record)

    assert isinstance(point, PointStruct)

    assert point.id == generate_point_id(
        record.chunk_id
    )

    assert point.payload["chunk_id"] == (
        record.chunk_id
    )

    assert point.payload["metadata"]["page"] == 1

    assert point.payload["model_name"] == (
        "test-text-model"
    )


def test_text_upsert(store):

    count = store.upsert([
        create_text_record()
    ])

    assert count == 1

    assert store.count("text") == 1

    assert store.count("image") == 0


def test_image_upsert(store):

    count = store.upsert([
        create_image_record()
    ])

    assert count == 1

    assert store.count("image") == 1

    assert store.count("text") == 0


def test_mixed_modality_upsert(store):

    count = store.upsert([
        create_text_record(),
        create_image_record()
    ])

    assert count == 2

    assert store.count("text") == 1

    assert store.count("image") == 1


def test_batch_upsert(store):

    records = [

        create_text_record(
            chunk_id=f"text_{index}"
        )

        for index in range(5)
    ]

    assert store.upsert(records) == 5

    assert store.count("text") == 5


def test_empty_upsert(store):

    assert store.upsert([]) == 0

    assert store.count("text") == 0


def test_invalid_embedding_dimension(store):

    record = create_text_record(
        vector=[1.0, 0.0]
    )

    with pytest.raises(
        ValueError,
        match="dimension"
    ):

        store.upsert([record])


def test_embedding_model_mismatch(store):

    record = create_text_record(
        model_name="different-model"
    )

    with pytest.raises(
        ValueError,
        match="model mismatch"
    ):

        store.upsert([record])


def test_validation_before_insertion(store):

    valid_record = create_text_record()

    invalid_record = create_text_record(
        chunk_id="invalid_chunk",
        vector=[1.0, 0.0]
    )

    with pytest.raises(ValueError):

        store.upsert([
            valid_record,
            invalid_record
        ])

    assert store.count("text") == 0


def test_text_similarity_search(store):

    store.upsert([

        create_text_record(
            chunk_id="text_001",
            vector=[1.0, 0.0, 0.0],
            content="Machine learning"
        ),

        create_text_record(
            chunk_id="text_002",
            vector=[0.8, 0.6, 0.0],
            content="Deep learning"
        ),

        create_text_record(
            chunk_id="text_003",
            vector=[0.0, 0.0, 1.0],
            content="Football"
        )
    ])

    results = store.search(
        query_vector=np.array([1.0, 0.0, 0.0]),
        modality="text",
        model_name="test-text-model",
        top_k=3
    )

    assert len(results) == 3

    assert results[0].content == (
        "Machine learning"
    )

    assert results[0].score == pytest.approx(1.0)

    assert results[1].score == pytest.approx(0.8)

    assert results[2].score == pytest.approx(0.0)


def test_image_similarity_search(store):

    store.upsert([
        create_image_record()
    ])

    results = store.search(
        query_vector=np.array(
            [1.0, 0.0, 0.0, 0.0]
        ),
        modality="image",
        model_name="test-image-model"
    )

    assert len(results) == 1

    assert results[0].modality == "image"

    assert results[0].score == pytest.approx(1.0)

    assert results[0].metadata["image_path"] == (
        "storage/images/sample.png"
    )


def test_search_top_k(store):

    store.upsert([

        create_text_record(
            chunk_id=f"text_{index}"
        )

        for index in range(5)
    ])

    results = store.search(
        query_vector=np.array([1.0, 0.0, 0.0]),
        modality="text",
        model_name="test-text-model",
        top_k=2
    )

    assert len(results) == 2


def test_score_threshold(store):

    store.upsert([

        create_text_record(
            chunk_id="text_001",
            vector=[1.0, 0.0, 0.0]
        ),

        create_text_record(
            chunk_id="text_002",
            vector=[0.0, 1.0, 0.0]
        )
    ])

    results = store.search(
        query_vector=np.array([1.0, 0.0, 0.0]),
        modality="text",
        model_name="test-text-model",
        score_threshold=0.5
    )

    assert len(results) == 1


def test_invalid_query_dimension(store):

    with pytest.raises(ValueError):

        store.search(
            query_vector=np.array([1.0, 0.0]),
            modality="text",
            model_name="test-text-model"
        )


def test_query_model_mismatch(store):

    with pytest.raises(
        ValueError,
        match="model mismatch"
    ):

        store.search(
            query_vector=np.array([1.0, 0.0, 0.0]),
            modality="text",
            model_name="wrong-model"
        )


def test_empty_collection_search(store):

    results = store.search(
        query_vector=np.array([1.0, 0.0, 0.0]),
        modality="text",
        model_name="test-text-model"
    )

    assert results == []


def test_duplicate_upsert(store):

    record = create_text_record()

    store.upsert([record])

    store.upsert([record])

    assert store.count("text") == 1


def test_existing_point_update(store):

    store.upsert([

        create_text_record(
            content="Original content"
        )
    ])

    store.upsert([

        create_text_record(
            content="Updated content"
        )
    ])

    results = store.search(
        query_vector=np.array([1.0, 0.0, 0.0]),
        modality="text",
        model_name="test-text-model"
    )

    assert store.count("text") == 1

    assert results[0].content == "Updated content"

@pytest.fixture
def filtered_store(store):
    """
    Populate the existing in-memory store
    with records containing different metadata.
    """

    samples = [
        ("chunk_1", "report.pdf", 1, "text"),
        ("chunk_2", "report.pdf", 5, "table"),
        ("chunk_3", "report.pdf", 10, "table"),
        ("chunk_4", "manual.pdf", 5, "text"),
        ("chunk_5", "manual.pdf", 10, "ocr")
    ]

    records = []

    for chunk_id, source, page, content_type in samples:

        record = EmbeddingRecord(
            chunk_id=chunk_id,

            vector=np.array(
                [1.0, 0.0, 0.0]
            ),

            content=f"Content from {source}",

            metadata={
                "source": source,
                "page": page,
                "content_type": content_type,
                "document_id": source
            },

            modality="text",

            model_name="test-text-model",

            normalized=True
        )

        records.append(record)

    store.upsert(records)

    return store


def search_with_filters(
    store,
    filters
):

    return store.search(
        query_vector=np.array(
            [1.0, 0.0, 0.0]
        ),

        modality="text",

        model_name="test-text-model",

        top_k=10,

        filters=filters
    )


def test_source_filter(filtered_store):

    results = search_with_filters(
        filtered_store,
        {"source": "report.pdf"}
    )

    assert len(results) == 3

    assert all(
        result.source == "report.pdf"
        for result in results
    )


def test_page_filter(filtered_store):

    results = search_with_filters(
        filtered_store,
        {"page": 5}
    )

    assert len(results) == 2

    assert all(
        result.page == 5
        for result in results
    )


def test_content_type_filter(filtered_store):

    results = search_with_filters(
        filtered_store,
        {"content_type": "table"}
    )

    assert len(results) == 2


def test_document_filter(filtered_store):

    results = search_with_filters(
        filtered_store,
        {"document_id": "manual.pdf"}
    )

    assert len(results) == 2


def test_multiple_value_filter(filtered_store):

    results = search_with_filters(
        filtered_store,
        {
            "content_type": [
                "table",
                "ocr"
            ]
        }
    )

    assert len(results) == 3


def test_page_range_filter(filtered_store):

    results = search_with_filters(
        filtered_store,
        {
            "page": {
                "gte": 5,
                "lte": 10
            }
        }
    )

    assert len(results) == 4


def test_combined_metadata_filter(filtered_store):

    results = search_with_filters(
        filtered_store,
        {
            "source": "report.pdf",
            "content_type": "table",
            "page": 10
        }
    )

    assert len(results) == 1

    assert results[0].chunk_id == "chunk_3"


def test_no_matching_metadata(filtered_store):

    results = search_with_filters(
        filtered_store,
        {
            "source": "nonexistent.pdf"
        }
    )

    assert results == []


def test_filtered_count(filtered_store):

    count = filtered_store.count(
        modality="text",
        filters={
            "content_type": "table"
        }
    )

    assert count == 2


def test_model_filter_protection(filtered_store):

    # Simulate an older embedding model whose
    # vectors have the same dimensions.
    filtered_store.client.upsert(
        collection_name="test_text",
        points=[
            PointStruct(
                id=999,
                vector=[1.0, 0.0, 0.0],
                payload={
                    "chunk_id": "old_chunk",
                    "content": "Old model content",
                    "metadata": {
                        "source": "report.pdf"
                    },
                    "modality": "text",
                    "model_name": "old-model"
                }
            )
        ],
        wait=True
    )

    results = search_with_filters(
        filtered_store,
        {"source": "report.pdf"}
    )

    assert len(results) == 3

    assert all(
        result.model_name == "test-text-model"
        for result in results
    )

    assert filtered_store.count("text") == 5


def test_duplicate_records_in_batch(store):

    record = create_text_record()

    with pytest.raises(
        ValueError,
        match="Duplicate"
    ):

        store.upsert([
            record,
            record
        ])

    assert store.count("text") == 0


def test_delete_chunk(store):

    store.upsert([
        create_text_record()
    ])

    store.delete(
        chunk_ids=["text_001"],
        modality="text"
    )

    assert store.count("text") == 0


def test_delete_multiple_chunks(store):

    store.upsert([

        create_text_record(
            chunk_id=f"chunk_{index}"
        )

        for index in range(5)
    ])

    store.delete(
        chunk_ids=[
            "chunk_0",
            "chunk_1",
            "chunk_2"
        ],
        modality="text"
    )

    assert store.count("text") == 2


def test_delete_nonexistent_chunk(store):

    store.delete(
        chunk_ids=["nonexistent"],
        modality="text"
    )

    assert store.count("text") == 0


def test_empty_deletion(store):

    store.upsert([
        create_text_record()
    ])

    store.delete(
        chunk_ids=[],
        modality="text"
    )

    assert store.count("text") == 1


def test_duplicate_deletion_ids(store):

    store.upsert([
        create_text_record()
    ])

    store.delete(
        chunk_ids=[
            "text_001",
            "text_001"
        ],
        modality="text"
    )

    assert store.count("text") == 0


def test_modality_specific_deletion(store):

    store.upsert([
        create_text_record(),
        create_image_record()
    ])

    store.delete(
        chunk_ids=["text_001"],
        modality="text"
    )

    assert store.count("text") == 0

    assert store.count("image") == 1
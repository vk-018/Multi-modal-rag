import pytest

from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct
)

from src.core.config import config

from src.vectorstore import (
    create_qdrant_client,
    CollectionManager,
    CollectionSpec
)


@pytest.fixture
def client():
    """
    Create an isolated database for each test.
    """

    database_client = create_qdrant_client(
        mode="memory"
    )

    try:

        yield database_client

    finally:

        database_client.close()


@pytest.fixture
def manager(client):

    return CollectionManager(client)


def test_collection_creation(
    client,
    manager
):

    manager.ensure_collections()

    assert client.collection_exists(
        config.TEXT_COLLECTION_NAME
    )

    assert client.collection_exists(
        config.IMAGE_COLLECTION_NAME
    )


def test_text_collection_configuration(
    client,
    manager
):

    manager.ensure_collections()

    info = client.get_collection(
        config.TEXT_COLLECTION_NAME
    )

    vectors = info.config.params.vectors

    assert vectors.size == (
        config.TEXT_EMBEDDING_DIMENSION
    )

    assert vectors.distance == Distance.COSINE


def test_image_collection_configuration(
    client,
    manager
):

    manager.ensure_collections()

    info = client.get_collection(
        config.IMAGE_COLLECTION_NAME
    )

    vectors = info.config.params.vectors

    assert vectors.size == (
        config.IMAGE_EMBEDDING_DIMENSION
    )

    assert vectors.distance == Distance.COSINE


def test_collection_routing(manager):

    assert manager.get_collection_name(
        "text"
    ) == config.TEXT_COLLECTION_NAME

    assert manager.get_collection_name(
        "image"
    ) == config.IMAGE_COLLECTION_NAME


def test_invalid_modality(manager):

    with pytest.raises(ValueError):

        manager.get_spec("audio")


def test_idempotent_initialization(
    client,
    manager
):

    manager.ensure_collections()

    manager.ensure_collections()

    collections = client.get_collections()

    assert len(collections.collections) == 2


def test_existing_data_preserved(
    client,
    manager
):

    manager.ensure_collections()

    collection_name = manager.get_collection_name(
        "text"
    )

    dimension = manager.get_spec(
        "text"
    ).dimension

    vector = [1.0] + [0.0] * (dimension - 1)

    client.upsert(
        collection_name=collection_name,
        points=[
            PointStruct(
                id=1,
                vector=vector,
                payload={
                    "content": "Sample content"
                }
            )
        ],
        wait=True
    )

    # Reinitialize collections.
    manager.ensure_collections()

    count = client.count(
        collection_name=collection_name,
        exact=True
    ).count

    assert count == 1


def test_dimension_mismatch(
    client,
    manager
):

    spec = manager.get_spec("text")

    client.create_collection(
        collection_name=spec.name,
        vectors_config=VectorParams(
            size=spec.dimension + 1,
            distance=Distance.COSINE
        )
    )

    with pytest.raises(
        ValueError,
        match="dimension mismatch"
    ):

        manager.ensure_collections()

    # Confirm that the incompatible collection
    # was not deleted or recreated.
    info = client.get_collection(spec.name)

    assert info.config.params.vectors.size == (
        spec.dimension + 1
    )


def test_distance_mismatch(
    client,
    manager
):

    spec = manager.get_spec("text")

    client.create_collection(
        collection_name=spec.name,
        vectors_config=VectorParams(
            size=spec.dimension,
            distance=Distance.EUCLID
        )
    )

    with pytest.raises(
        ValueError,
        match="distance mismatch"
    ):

        manager.ensure_collections()


def test_named_vector_mismatch(
    client,
    manager
):

    spec = manager.get_spec("text")

    client.create_collection(
        collection_name=spec.name,
        vectors_config={
            "text": VectorParams(
                size=spec.dimension,
                distance=Distance.COSINE
            )
        }
    )

    with pytest.raises(
        ValueError,
        match="single-vector configuration"
    ):

        manager.ensure_collections()


def test_invalid_collection_dimension():

    with pytest.raises(ValueError):

        CollectionSpec(
            name="test_collection",
            dimension=0,
            modality="text",
            model_name="test-model"
        )


def test_duplicate_collection_names(client):

    text_spec = CollectionSpec(
        name="same_collection",
        dimension=384,
        modality="text",
        model_name="text-model"
    )

    image_spec = CollectionSpec(
        name="same_collection",
        dimension=512,
        modality="image",
        model_name="image-model"
    )

    with pytest.raises(
        ValueError,
        match="different names"
    ):

        CollectionManager(
            client=client,
            text_spec=text_spec,
            image_spec=image_spec
        )


def test_custom_collection_specs(client):

    manager = CollectionManager(
        client=client,
        text_spec=CollectionSpec(
            name="custom_text",
            dimension=3,
            modality="text",
            model_name="mock-text-model"
        ),
        image_spec=CollectionSpec(
            name="custom_image",
            dimension=4,
            modality="image",
            model_name="mock-image-model"
        )
    )

    manager.ensure_collections()

    text_info = client.get_collection(
        "custom_text"
    )

    image_info = client.get_collection(
        "custom_image"
    )

    assert text_info.config.params.vectors.size == 3

    assert image_info.config.params.vectors.size == 4
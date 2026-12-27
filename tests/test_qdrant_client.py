import pytest

from qdrant_client.models import (
    Distance,
    VectorParams
)

from src.vectorstore import create_qdrant_client


def test_memory_client():

    client = create_qdrant_client(
        mode="memory"
    )

    try:

        collections = client.get_collections()

        assert collections.collections == []

    finally:

        client.close()


def test_local_client(tmp_path):

    storage_path = tmp_path / "qdrant"

    client = create_qdrant_client(
        mode="local",
        path=storage_path
    )

    try:

        assert storage_path.exists()

        assert storage_path.is_dir()

    finally:

        client.close()


def test_local_persistence(tmp_path):

    storage_path = tmp_path / "qdrant"

    client = create_qdrant_client(
        mode="local",
        path=storage_path
    )

    try:

        client.create_collection(
            collection_name="test_collection",
            vectors_config=VectorParams(
                size=3,
                distance=Distance.COSINE
            )
        )

    finally:

        client.close()

    # Reopen the same database directory.
    reopened_client = create_qdrant_client(
        mode="local",
        path=storage_path
    )

    try:

        assert reopened_client.collection_exists(
            collection_name="test_collection"
        )

    finally:

        reopened_client.close()


def test_memory_client_isolation():

    client1 = create_qdrant_client(
        mode="memory"
    )

    client2 = create_qdrant_client(
        mode="memory"
    )

    try:

        client1.create_collection(
            collection_name="test_collection",
            vectors_config=VectorParams(
                size=3,
                distance=Distance.COSINE
            )
        )

        assert not client2.collection_exists(
            collection_name="test_collection"
        )

    finally:

        client1.close()

        client2.close()


def test_invalid_mode():

    with pytest.raises(
        ValueError,
        match="Unsupported Qdrant mode"
    ):

        create_qdrant_client(
            mode="invalid"
        )


def test_invalid_timeout():

    with pytest.raises(ValueError):

        create_qdrant_client(
            mode="memory",
            timeout=0
        )


def test_invalid_server_url():

    with pytest.raises(
        ValueError,
        match="Invalid Qdrant server URL"
    ):

        create_qdrant_client(
            mode="server",
            url="invalid-url"
        )


def test_mode_normalization():

    client = create_qdrant_client(
        mode=" MEMORY "
    )

    try:

        assert client.get_collections().collections == []

    finally:

        client.close()
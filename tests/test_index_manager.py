from unittest.mock import Mock

import pytest

from qdrant_client.models import (
    UpdateStatus
)

from src.vectorstore.index_manager import (
    IndexManager,
    PAYLOAD_INDEXES
)


@pytest.mark.parametrize(
    "mode",
    ["memory", "local"]
)
def test_local_indexing_not_supported(mode):

    client = Mock()

    manager = IndexManager(
        client=client,
        mode=mode
    )

    assert manager.supports_indexing is False

    assert manager.configure_vector_index(
        "test_collection"
    ) is False

    assert manager.ensure_payload_indexes(
        "test_collection"
    ) == 0

    assert manager.get_search_params() is None

    client.update_collection.assert_not_called()

    client.create_payload_index.assert_not_called()


def test_server_indexing_supported():

    manager = IndexManager(
        client=Mock(),
        mode="server"
    )

    assert manager.supports_indexing is True


def test_invalid_mode():

    with pytest.raises(ValueError):

        IndexManager(
            client=Mock(),
            mode="invalid"
        )


def test_configure_vector_index():

    client = Mock()

    client.update_collection.return_value = True

    manager = IndexManager(
        client=client,
        mode="server"
    )

    assert manager.configure_vector_index(
        "test_collection"
    ) is True

    client.update_collection.assert_called_once()

    arguments = (
        client.update_collection.call_args.kwargs
    )

    assert arguments["collection_name"] == (
        "test_collection"
    )

    assert arguments["hnsw_config"].m > 0


def test_vector_index_configuration_failure():

    client = Mock()

    client.update_collection.return_value = False

    manager = IndexManager(
        client=client,
        mode="server"
    )

    with pytest.raises(RuntimeError):

        manager.configure_vector_index(
            "test_collection"
        )


def test_create_missing_payload_indexes():

    client = Mock()

    client.get_collection.return_value.payload_schema = {}

    client.create_payload_index.return_value.status = (
        UpdateStatus.COMPLETED
    )

    manager = IndexManager(
        client=client,
        mode="server"
    )

    count = manager.ensure_payload_indexes(
        "test_collection"
    )

    assert count == len(PAYLOAD_INDEXES)

    assert (
        client.create_payload_index.call_count
        == len(PAYLOAD_INDEXES)
    )


def test_skip_existing_payload_indexes():

    client = Mock()

    existing_schema = {}

    for field, schema in PAYLOAD_INDEXES.items():

        existing_schema[field] = Mock(
            data_type=schema
        )

    client.get_collection.return_value.payload_schema = (
        existing_schema
    )

    manager = IndexManager(
        client=client,
        mode="server"
    )

    count = manager.ensure_payload_indexes(
        "test_collection"
    )

    assert count == 0

    client.create_payload_index.assert_not_called()


def test_approximate_search_parameters():

    manager = IndexManager(
        client=Mock(),
        mode="server"
    )

    params = manager.get_search_params()

    assert params.exact is False

    assert params.hnsw_ef > 0


def test_exact_search_parameters():

    manager = IndexManager(
        client=Mock(),
        mode="server"
    )

    params = manager.get_search_params(
        exact=True
    )

    assert params.exact is True
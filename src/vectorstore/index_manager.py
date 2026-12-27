from typing import Any

from qdrant_client import QdrantClient

from qdrant_client.models import (
    HnswConfigDiff,
    OptimizersConfigDiff,
    PayloadSchemaType,
    SearchParams,
    UpdateStatus
)

from src.core.config import config
from src.core.logger import logger


# Frequently filtered payload fields.
PAYLOAD_INDEXES = {
    "metadata.document_id": PayloadSchemaType.KEYWORD,

    "metadata.source": PayloadSchemaType.KEYWORD,

    "metadata.content_type": PayloadSchemaType.KEYWORD,

    "metadata.page": PayloadSchemaType.INTEGER,

    "model_name": PayloadSchemaType.KEYWORD
}


class IndexManager:
    """
    Manage Qdrant index configuration,
    payload indexes and collection statistics.
    """

    def __init__(
        self,
        client: QdrantClient,
        mode: str = config.QDRANT_MODE
    ):

        mode = mode.strip().lower()

        if mode not in {
            "memory",
            "local",
            "server"
        }:

            raise ValueError(
                f"Unsupported Qdrant mode: {mode}"
            )

        self.client = client

        self.mode = mode

    @property
    def supports_indexing(self) -> bool:
        """
        Advanced index management is supported
        by the full Qdrant server.
        """

        return self.mode == "server"

    def configure_vector_index(
        self,
        collection_name: str
    ) -> bool:
        """
        Configure HNSW and optimizer settings.

        Returns False when server indexing
        is unavailable.
        """

        if not self.supports_indexing:

            logger.debug(
                "vector_index_configuration_skipped",
                collection=collection_name,
                mode=self.mode
            )

            return False

        logger.info(
            "vector_index_configuration_started",
            collection=collection_name
        )

        result = self.client.update_collection(
            collection_name=collection_name,

            hnsw_config=HnswConfigDiff(
                m=config.HNSW_M,

                ef_construct=(
                    config.HNSW_EF_CONSTRUCT
                ),

                full_scan_threshold=(
                    config.HNSW_FULL_SCAN_THRESHOLD
                )
            ),

            optimizers_config=OptimizersConfigDiff(
                indexing_threshold=(
                    config.QDRANT_INDEXING_THRESHOLD
                )
            )
        )

        if not result:

            raise RuntimeError(
                f"Failed to configure vector index "
                f"for {collection_name}"
            )

        logger.info(
            "vector_index_configuration_completed",
            collection=collection_name
        )

        return True

    def ensure_payload_indexes(
        self,
        collection_name: str
    ) -> int:
        """
        Create missing payload indexes.

        Returns the number of newly created indexes.
        """

        if not self.supports_indexing:

            return 0

        if not config.QDRANT_ENABLE_PAYLOAD_INDEXES:

            return 0

        # Retrieve existing payload index information.
        collection_info = self.client.get_collection(
            collection_name=collection_name
        )

        existing_indexes = (
            collection_info.payload_schema or {}
        )

        created_count = 0

        for field_name, field_schema in (
            PAYLOAD_INDEXES.items()
        ):

            # Avoid recreating existing indexes.
            if field_name in existing_indexes:

                existing_schema = (
                    existing_indexes[field_name]
                )

                if (
                    existing_schema.data_type.value
                    != field_schema.value
                ):

                    raise ValueError(
                        f"Payload index type mismatch "
                        f"for {field_name}"
                    )

                continue

            result = self.client.create_payload_index(
                collection_name=collection_name,

                field_name=field_name,

                field_schema=field_schema,

                wait=True
            )

            if result.status != UpdateStatus.COMPLETED:

                raise RuntimeError(
                    f"Payload index creation failed "
                    f"for {field_name}"
                )

            created_count += 1

            logger.info(
                "payload_index_created",
                collection=collection_name,
                field=field_name,
                schema=field_schema.value
            )

        return created_count

    def get_search_params(
        self,
        exact: bool = False
    ) -> SearchParams | None:
        """
        Construct server-specific search parameters.
        """

        if not self.supports_indexing:

            return None

        if exact:

            return SearchParams(
                exact=True
            )

        return SearchParams(
            hnsw_ef=config.HNSW_EF_SEARCH,
            exact=False
        )

    def get_collection_stats(
        self,
        collection_name: str
    ) -> dict[str, Any]:
        """
        Retrieve collection health and statistics.
        """

        info = self.client.get_collection(
            collection_name=collection_name
        )

        return {
            "collection_name": collection_name,

            "mode": self.mode,

            "status": info.status.value,

            "optimizer_status": (
                info.optimizer_status.model_dump(
                    mode="json"
                )
                if hasattr(
                    info.optimizer_status,
                    "model_dump"
                )
                else str(info.optimizer_status)
            ),

            "points_count": info.points_count,

            "indexed_vectors_count": (
                info.indexed_vectors_count
            ),

            "segments_count": info.segments_count,

            "payload_indexes": list(
                (info.payload_schema or {}).keys()
            ),

            "supports_indexing": (
                self.supports_indexing
            )
        }
import math

#from copy import deepcopy
from time import perf_counter    #to measure execution time
from collections import defaultdict       
from typing import Any

import numpy as np

from qdrant_client import QdrantClient

from qdrant_client.models import (
    PointStruct,    #Represent a database record
    UpdateStatus,    #Check database operation status
    PointIdsList,
    FilterSelector,
    Filter,         #	Define search restrictions
    FieldCondition,   #Define a condition on a payload field
    MatchValue    #Match an exact field value
   
)

from src.vectorstore.metadata_utils import (
    serialize_metadata,
    build_metadata_filter
)

from src.core.config import config
from src.core.logger import logger

from src.embeddings.embedding_record import (
    EmbeddingRecord,
    Modality
)

from src.embeddings.embedding_utils import (
    iter_batches
)

from src.vectorstore.base_vectorstore import (
    BaseVectorStore
)

from src.vectorstore.search_result import (
    SearchResult
)

from src.vectorstore.qdrant_client import (
    create_qdrant_client
)

from src.vectorstore.collection_manager import (
    CollectionManager,
    CollectionSpec
)

from src.vectorstore.vector_store_utils import (
    generate_point_id,
    validate_vector,
    validate_unique_records
)

from src.vectorstore.index_manager import (
    IndexManager
)


class QdrantStore(BaseVectorStore):
    """
    Qdrant-based implementation of the vector
    store interface.

    Supports separate text and image embedding
    collections.
    """

    def __init__(
        self,
        mode: str = config.QDRANT_MODE,
        client: QdrantClient | None = None,
        batch_size: int = config.VECTOR_BATCH_SIZE,
        text_spec: CollectionSpec | None = None,
        image_spec: CollectionSpec | None = None
    ):

        if batch_size <= 0:

            raise ValueError(
                "Vector batch size must be positive"
            )

        self.batch_size = batch_size

        # Track whether this store owns the client.
        self._owns_client = client is None

        self.client = (
            create_qdrant_client()
            if client is None
            else client
        )

        self.index_manager = IndexManager(
            client=self.client,
            mode=mode
        )

        try:

            self.collection_manager = CollectionManager(
                client=self.client,
                text_spec=text_spec,
                image_spec=image_spec
            )

        except Exception:

            if self._owns_client:

                self.client.close()

            raise

    def ensure_collections(self) -> None:
        """
        Initialize and validate modality collections.
        """

        self.collection_manager.ensure_collections()

    def validate_record(
        self,
        record: EmbeddingRecord
    ) -> np.ndarray:
        """
        Validate an embedding record against its
        target collection specification.
        """

        if not isinstance(record, EmbeddingRecord):

            raise TypeError(
                "Expected an EmbeddingRecord object"
            )

        spec = self.collection_manager.get_spec(
            record.modality
        )

        # Matching dimensions alone are insufficient.
        # The embedding model must also match.
        if record.model_name != spec.model_name:

            raise ValueError(
                f"Embedding model mismatch for "
                f"'{record.chunk_id}': "
                f"expected {spec.model_name}, "
                f"received {record.model_name}"
            )

        return validate_vector(
            vector=record.vector,
            expected_dimension=spec.dimension,
            normalized=record.normalized
        )

    def record_to_point(
        self,
        record: EmbeddingRecord
        ) -> PointStruct:
        """
        Convert an embedding record into a
        Qdrant-compatible point.
        """

        vector = self.validate_record(record)

        point_id = generate_point_id(
            record.chunk_id
        )

        # Convert metadata into JSON-compatible values.
        metadata = serialize_metadata(
            record.metadata
        )

        payload = {
            "chunk_id": record.chunk_id,

            "content": record.content,

            "metadata": metadata,

            "modality": record.modality,

            "model_name": record.model_name,

            "normalized": record.normalized,

            "dimension": int(vector.size)
        }

        return PointStruct(
            id=point_id,
            vector=vector.tolist(),
            payload=payload
        )

    def upsert(
        self,
        records: list[EmbeddingRecord]
    ) -> int:
        """
        Insert or update embedding records using
        modality-based routing and batch processing.
        """

        if not records:

            return 0
        # Reject duplicate records in the same request.
        validate_unique_records(records)

        start_time = perf_counter()

        logger.info(
            "vector_upsert_started",
            record_count=len(records),
            batch_size=self.batch_size
        )

        grouped_points: dict[
            Modality,
            list[PointStruct]
        ] = defaultdict(list)

        processed_count = 0

        try:

            # Validate all records before writing
            # anything into the database.
            for record in records:

                point = self.record_to_point(record)

                grouped_points[
                    record.modality
                ].append(point)

            self.ensure_collections()

            # Insert each modality into its
            # corresponding collection.
            for modality, points in grouped_points.items():

                collection_name = (
                    self.collection_manager
                    .get_collection_name(modality)
                )

                for batch in iter_batches(
                    points,
                    self.batch_size
                ):

                    result = self.client.upsert(
                        collection_name=collection_name,
                        points=list(batch),
                        wait=True
                    )

                    if result.status != UpdateStatus.COMPLETED:

                        raise RuntimeError(
                            "Vector upsert did not complete"
                        )

                    processed_count += len(batch)

                    logger.info(
                        "vector_batch_upsert_completed",
                        collection=collection_name,
                        modality=modality,
                        batch_count=len(batch),
                        processed_count=processed_count
                    )

            logger.info(
                "vector_upsert_completed",
                processed_count=processed_count,
                duration_seconds=round(
                    perf_counter() - start_time,
                    3
                )
            )

            return processed_count

        except Exception:

            logger.exception(
                "vector_upsert_failed",
                processed_count=processed_count,
                record_count=len(records)
            )

            raise

    def search(
        self,
        query_vector: np.ndarray,
        modality: Modality,
        model_name: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None
    ) -> list[SearchResult]:
        """
        Perform filtered similarity search within
        the specified embedding collection.
        """

        if top_k <= 0:

            raise ValueError(
                "Top K must be positive"
            )

        if score_threshold is not None:

            if (
                not math.isfinite(score_threshold)
                or not -1 <= score_threshold <= 1
            ):

                raise ValueError(
                    "Cosine score threshold must be "
                    "between -1 and 1"
                )

        spec = self.collection_manager.get_spec(
            modality
        )

        # Ensure query and stored embeddings belong
        # to the same embedding space.
        if model_name != spec.model_name:

            raise ValueError(
                f"Query model mismatch: "
                f"expected {spec.model_name}, "
                f"received {model_name}"
            )

        vector = validate_vector(
            vector=query_vector,
            expected_dimension=spec.dimension
        )

        # Combine user metadata conditions with
        # the mandatory embedding model condition.
        query_filter = build_metadata_filter(
            filters=filters,
            model_name=spec.model_name
        )

        logger.info(
            "vector_search_started",
            collection=spec.name,
            modality=modality,
            top_k=top_k,
            filtered=bool(filters)
        )

        response = self.client.query_points(
            collection_name=spec.name,
            query=vector.tolist(),
            query_filter=query_filter,
            search_params=(
                self.index_manager.get_search_params()
            ),
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
            with_vectors=False
        )

        results: list[SearchResult] = []

        for point in response.points:

            payload = point.payload or {}

            result = SearchResult(
                chunk_id=payload["chunk_id"],
                score=point.score,
                content=payload["content"],
                metadata=payload["metadata"],
                modality=payload["modality"],
                model_name=payload["model_name"]
            )

            results.append(result)

        logger.info(
            "vector_search_completed",
            collection=spec.name,
            result_count=len(results)
        )

        return results

    def count(
        self,
        modality: Modality,
        filters: dict[str, Any] | None = None
    ) -> int:
        """
        Return the exact number of compatible
        points satisfying the metadata filters.
        """

        spec = self.collection_manager.get_spec(
            modality
        )

        count_filter = build_metadata_filter(
            filters=filters,
            model_name=spec.model_name
        )

        response = self.client.count(
            collection_name=spec.name,
            count_filter=count_filter,
            exact=True
        )

        return response.count

    def delete(
        self,
        chunk_ids: list[str],
        modality: Modality
    ) -> None:
        """
        Delete specific chunks from the selected
        modality collection.
        """

        collection_name = (
            self.collection_manager
            .get_collection_name(modality)
        )

        if not chunk_ids:

            return

        # Convert application chunk IDs into
        # deterministic Qdrant point IDs.
        point_ids = [
            generate_point_id(chunk_id)
            for chunk_id in chunk_ids
        ]

        # Remove repeated deletion identifiers.
        point_ids = list(
            dict.fromkeys(point_ids)
        )

        logger.info(
            "vector_deletion_started",
            collection=collection_name,
            point_count=len(point_ids)
        )

        try:

            if not self.client.collection_exists(
                collection_name
            ):

                return

            self._delete_point_ids(
                point_ids=point_ids,
                modality=modality
            )

          

            logger.info(
                "vector_deletion_completed",
                collection=collection_name,
                requested_count=len(point_ids)
            )

        except Exception:

            logger.exception(
                "vector_deletion_failed",
                collection=collection_name
            )

            raise

    def delete_document(
        self,
        document_id: str
    ) -> None:
        """
        Delete all indexed points belonging to
        a document across both modality collections.
        """

        if not isinstance(document_id, str):

            raise TypeError(
                "Document ID must be a string"
            )

        if not document_id.strip():

            raise ValueError(
                "Document ID cannot be empty"
            )

        # Match every point belonging to the document,
        # regardless of its embedding model.
        document_filter = build_metadata_filter(
            filters={
                "document_id": document_id
            }
        )

        logger.info(
            "document_deletion_started",
            document_id=document_id
        )

        try:

            for modality in ("text", "image"):

                collection_name = (
                    self.collection_manager
                    .get_collection_name(modality)
                )

                if not self.client.collection_exists(
                    collection_name
                ):

                    continue

                result = self.client.delete(
                    collection_name=collection_name,

                    points_selector=FilterSelector(
                        filter=document_filter
                    ),

                    wait=True
                )

                if result.status != UpdateStatus.COMPLETED:

                    raise RuntimeError(
                        "Document deletion did not complete"
                    )

                logger.info(
                    "document_collection_deletion_completed",
                    document_id=document_id,
                    collection=collection_name
                )

            logger.info(
                "document_deletion_completed",
                document_id=document_id
            )

        except Exception:

            logger.exception(
                "document_deletion_failed",
                document_id=document_id
            )

            raise

    def close(self) -> None:
        """
        Release database resources owned
        by this vector store.
        """

        if self._owns_client:

            self.client.close()

            self._owns_client = False

            logger.info(
                "qdrant_store_closed"
            )

    def _get_document_point_ids(
        self,
        document_id: str,
        modality: Modality
    ) -> set[str]:
        """
        Retrieve all existing point IDs belonging
        to a document within one collection.
        """

        collection_name = (
            self.collection_manager
            .get_collection_name(modality)
        )

        if not self.client.collection_exists(
            collection_name
        ):

            return set()

        document_filter = build_metadata_filter(
            filters={
                "document_id": document_id
            }
        )

        point_ids: set[str] = set()

        offset = None

        while True:

            points, next_offset = self.client.scroll(
                collection_name=collection_name,

                scroll_filter=document_filter,

                limit=self.batch_size,

                offset=offset,

                with_payload=False,

                with_vectors=False
            )

            for point in points:

                point_ids.add(
                    str(point.id)
                )

            # No remaining records.
            if next_offset is None:

                break

            offset = next_offset

        return point_ids

    def _delete_point_ids(
        self,
        point_ids: list[str],
        modality: Modality
    ) -> None:
        """
        Delete existing Qdrant point IDs directly,
        without regenerating their identifiers.
        """

        if not point_ids:

            return

        collection_name = (
            self.collection_manager
            .get_collection_name(modality)
        )

        for batch in iter_batches(
            point_ids,
            self.batch_size
        ):

            result = self.client.delete(
                collection_name=collection_name,

                points_selector=PointIdsList(
                    points=list(batch)
                ),

                wait=True
            )

            if result.status != UpdateStatus.COMPLETED:

                raise RuntimeError(
                    "Point deletion did not complete"
                )


    def replace_document(
        self,
        document_id: str,
        records: list[EmbeddingRecord]
    ) -> int:
        """
        Replace an indexed document with a new
        complete set of embedding records.

        New records are upserted before stale
        points are removed.
        """

        if not isinstance(document_id, str):

            raise TypeError(
                "Document ID must be a string"
            )

        if not document_id.strip():

            raise ValueError(
                "Document ID cannot be empty"
            )

        # Prevent accidental deletion when ingestion
        # or embedding unexpectedly returns no records.
        if not records:

            raise ValueError(
                "Replacement records cannot be empty"
            )

        start_time = perf_counter()

        validate_unique_records(records)

        new_point_ids: dict[
            Modality,
            set[str]
        ] = {
            "text": set(),
            "image": set()
        }

        # Validate every replacement record before
        # performing any database modifications.
        for record in records:

            if record.metadata.get(
                "document_id"
            ) != document_id:

                raise ValueError(
                    f"Document ID mismatch for "
                    f"chunk '{record.chunk_id}'"
                )

            point = self.record_to_point(record)

            new_point_ids[
                record.modality
            ].add(str(point.id))

        logger.info(
            "document_replacement_started",
            document_id=document_id,
            record_count=len(records)
        )

        try:

            self.ensure_collections()

            # Capture the existing document state.
            existing_point_ids = {
                modality: self._get_document_point_ids(
                    document_id=document_id,
                    modality=modality
                )

                for modality in ("text", "image")
            }

            # Insert or update the new document records.
            # Do not remove stale points until this succeeds.
            indexed_count = self.upsert(records)

            stale_count = 0

            # Remove points that no longer belong
            # to the updated document.
            for modality in ("text", "image"):

                stale_ids = (
                    existing_point_ids[modality]
                    - new_point_ids[modality]
                )

                if stale_ids:

                    self._delete_point_ids(
                        point_ids=sorted(stale_ids),
                        modality=modality
                    )

                    stale_count += len(stale_ids)

            logger.info(
                "document_replacement_completed",
                document_id=document_id,
                indexed_count=indexed_count,
                stale_count=stale_count,
                duration_seconds=round(
                    perf_counter() - start_time,
                    3
                )
            )

            return indexed_count

        except Exception:

            logger.exception(
                "document_replacement_failed",
                document_id=document_id
            )

            raise

    def initialize_indexes(self) -> dict[str, int]:
        """
        Configure vector indexes and create missing
        payload indexes for both collections.

        Intended for startup or maintenance,
        not for every upsert request.
        """

        self.ensure_collections()

        created_indexes = {}

        for modality in ("text", "image"):

            collection_name = (
                self.collection_manager
                .get_collection_name(modality)
            )

            self.index_manager.configure_vector_index(
                collection_name=collection_name
            )

            created_count = (
                self.index_manager.ensure_payload_indexes(
                    collection_name=collection_name
                )
            )

            created_indexes[
                collection_name
            ] = created_count

        return created_indexes


    def get_stats(self) -> dict[str, Any]:
        """
        Retrieve statistics for all existing
        modality collections.
        """

        stats = {}

        for modality in ("text", "image"):

            collection_name = (
                self.collection_manager
                .get_collection_name(modality)
            )

            if not self.client.collection_exists(
                collection_name
            ):

                stats[modality] = None

                continue

            stats[modality] = (
                self.index_manager.get_collection_stats(
                    collection_name=collection_name
                )
            )

        return stats
    def get_documents(
        self,
        modality: Modality = "text",
        filters: dict[str, Any] | None = None
    ) -> list[SearchResult]:
        """
        Retrieve stored document chunks without
        performing vector similarity search.
        """

        spec = self.collection_manager.get_spec(modality)

        query_filter = build_metadata_filter(
            filters=filters,
            model_name=spec.model_name
        )

        documents = []

        offset = None

        if not self.client.collection_exists(spec.name):
            return documents

        while True:

            # Retrieve points in batches.
            points, offset = self.client.scroll(
                collection_name=spec.name,
                scroll_filter=query_filter,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )

            for point in points:

                payload = point.payload or {}

                documents.append(
                    SearchResult(
                        chunk_id=payload["chunk_id"],
                        score=0.0,
                        content=payload["content"],
                        metadata=payload["metadata"],
                        modality=payload["modality"],
                        model_name=payload["model_name"]
                    )
                )

            # No more points remain.
            if offset is None:
                break

        return documents
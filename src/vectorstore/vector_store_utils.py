import uuid

import numpy as np

from src.embeddings.embedding_utils import (
    validate_embeddings
)


# Fixed namespace for deterministic point IDs.
POINT_ID_NAMESPACE = uuid.UUID(
    "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
)


def generate_point_id(
    chunk_id: str
) -> str:
    """
    Convert an original chunk ID into a
    deterministic Qdrant-compatible UUID.
    """

    if not isinstance(chunk_id, str):

        raise TypeError(
            "Chunk ID must be a string"
        )

    if not chunk_id.strip():

        raise ValueError(
            "Chunk ID cannot be empty"
        )

    point_id = uuid.uuid5(
        POINT_ID_NAMESPACE,
        chunk_id
    )

    return str(point_id)


def validate_vector(
    vector: np.ndarray,
    expected_dimension: int,
    normalized: bool = False
) -> np.ndarray:
    """
    Validate a single embedding vector before
    insertion or similarity search.
    """

    vector = np.asarray(
        vector,
        dtype=np.float32
    )

    if vector.ndim != 1:

        raise ValueError(
            "Vector must be one-dimensional"
        )

    # Reuse the existing batch validation utility.
    validated = validate_embeddings(
        vector.reshape(1, -1),
        expected_dimension=expected_dimension,
        expected_count=1,
        normalized=normalized
    )

    return validated[0]


from src.embeddings.embedding_record import (
    EmbeddingRecord
)


def validate_unique_records(
    records: list[EmbeddingRecord]
) -> None:
    """
    Reject duplicate point identities within
    a single indexing request.
    """

    seen = set()

    for record in records:

        if not isinstance(record, EmbeddingRecord):

            raise TypeError(
                "Expected an EmbeddingRecord object"
            )

        # Point IDs are unique within a collection,
        # rather than across the entire database.
        identity = (
            record.modality,
            record.chunk_id
        )

        if identity in seen:

            raise ValueError(
                f"Duplicate embedding record: "
                f"{record.modality}/{record.chunk_id}"
            )

        seen.add(identity)
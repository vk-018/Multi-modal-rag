import hashlib
import os
import uuid

from pathlib import Path


def generate_file_hash(
    file_path: str | Path
) -> str:
    """
    Generate a SHA256 fingerprint of file contents.
    """

    file_path = Path(file_path)

    if not file_path.is_file():

        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    sha256 = hashlib.sha256()

    # Read incrementally to avoid loading
    # the entire file into memory.
    with file_path.open("rb") as file:

        while block := file.read(1024 * 1024):

            sha256.update(block)

    return sha256.hexdigest()


def generate_document_id(
    file_path: str | Path
) -> str:
    """
    Generate a stable logical document ID
    based on the normalized absolute file path.
    """

    resolved_path = Path(
        file_path
    ).resolve()

    normalized_path = os.path.normcase(
        str(resolved_path)
    )

    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"multimodal-rag:{normalized_path}"
        )
    )


def resolve_document_id(
    file_path: str | Path,
    document_id: str | None = None
) -> str:
    """
    Use an explicit document ID when provided.
    Otherwise, generate a deterministic ID.
    """

    if document_id is None:

        return generate_document_id(
            file_path
        )

    if not isinstance(document_id, str):

        raise TypeError(
            "Document ID must be a string"
        )

    if not document_id.strip():

        raise ValueError(
            "Document ID cannot be empty"
        )

    return document_id.strip()


def generate_indexed_chunk_id(
    document_id: str,
    chunk_id: str
) -> str:
    """
    Scope an existing chunk ID to a logical
    document to prevent cross-document collisions.
    """

    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"multimodal-rag:{document_id}:{chunk_id}"
        )
    )
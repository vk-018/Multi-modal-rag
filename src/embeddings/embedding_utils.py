import torch

from src.core.config import config
from src.core.logger import logger

from collections.abc import Iterator, Sequence
from typing import TypeVar

import numpy as np

def resolve_device(
    device: str = config.EMBEDDING_DEVICE    #(auto)
) -> str:
    """
    Resolve the device used for embedding inference.
    """

    device = device.strip().lower()

    if device == "auto":

        if torch.cuda.is_available():
            resolved_device = "cuda"

        elif torch.backends.mps.is_available():
            resolved_device = "mps"

        else:
            resolved_device = "cpu"

    elif device == "cuda":

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but unavailable"
            )

        resolved_device = "cuda"

    elif device == "mps":

        if not torch.backends.mps.is_available():
            raise RuntimeError(
                "MPS requested but unavailable"
            )

        resolved_device = "mps"

    elif device == "cpu":

        resolved_device = "cpu"

    else:

        raise ValueError(
            f"Unsupported embedding device: {device}"
        )

    logger.info(
        "embedding_device_resolved",
        requested_device=device,
        resolved_device=resolved_device
    )

    return resolved_device


T = TypeVar("T")


def iter_batches(
    items: Sequence[T],
    batch_size: int
) -> Iterator[Sequence[T]]:
    """
    Yield consecutive batches from a sequence
    without changing the original item order.
    """

    if batch_size <= 0:
        raise ValueError(
            "Batch size must be positive"
        )

    for start in range(
        0,
        len(items),
        batch_size
    ):

        yield items[
            start:start + batch_size
        ]


def validate_embeddings(
    embeddings: np.ndarray,
    expected_dimension: int | None = None,
    expected_count: int | None = None,
    normalized: bool = False
) -> np.ndarray:
    """
    Validate an embedding matrix and standardize
    its data type to float32.
    """

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    # Expected shape: (number of vectors, dimension).
    if embeddings.ndim != 2:
        raise ValueError(
            "Embeddings must be a two-dimensional array"
        )

    if embeddings.shape[1] == 0:
        raise ValueError(
            "Embedding dimension cannot be zero"
        )

    if (
        expected_dimension is not None
        and embeddings.shape[1] != expected_dimension
    ):
        raise ValueError(
            f"Expected dimension {expected_dimension}, "
            f"received {embeddings.shape[1]}"
        )

    if (
        expected_count is not None
        and embeddings.shape[0] != expected_count
    ):
        raise ValueError(
            f"Expected {expected_count} embeddings, "
            f"received {embeddings.shape[0]}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Embeddings contain non-finite values"
        )

    # Calculate norms using higher precision.
    norms = np.linalg.norm(
        embeddings.astype(np.float64),
        axis=1
    )

    if np.any(norms == 0):
        raise ValueError(
            "Embeddings contain zero vectors"
        )

    if normalized and not np.allclose(
        norms,
        1.0,
        atol=1e-5,
        rtol=0
    ):
        raise ValueError(
            "Normalized embeddings must have unit norm"
        )

    return embeddings


def normalize_embeddings(
    embeddings: np.ndarray
) -> np.ndarray:
    """
    Apply L2 normalization independently
    to every embedding vector.
    """

    embeddings = validate_embeddings(
        embeddings
    )

    # Keep the second dimension for broadcasting.
    norms = np.linalg.norm(
        embeddings.astype(np.float64),
        axis=1,
        keepdims=True
    )

    normalized = embeddings / norms

    return validate_embeddings(
        normalized,
        expected_dimension=embeddings.shape[1],
        expected_count=embeddings.shape[0],
        normalized=True
    )


def cosine_similarity(
    query: np.ndarray,
    embeddings: np.ndarray
) -> np.ndarray:
    """
    Calculate cosine similarity between a single
    query vector and multiple embedding vectors.
    """

    query = np.asarray(
        query,
        dtype=np.float32
    )

    if query.ndim != 1:
        raise ValueError(
            "Query must be a one-dimensional vector"
        )

    embeddings = validate_embeddings(
        embeddings,
        expected_dimension=query.size
    )

    normalized_query = normalize_embeddings(
        query.reshape(1, -1)
    )[0]

    normalized_documents = normalize_embeddings(
        embeddings
    )

    scores = (
        normalized_documents @ normalized_query
    )

    # Protect against floating-point rounding errors.
    return np.clip(
        scores,
        -1.0,
        1.0
    )

def dot_product_similarity(
    query: np.ndarray,
    embeddings: np.ndarray
) -> np.ndarray:
    """
    Calculate dot product similarity between
    a query vector and an embedding matrix.
    """

    query = np.asarray(
        query,
        dtype=np.float32
    )

    if query.ndim != 1:
        raise ValueError(
            "Query must be a one-dimensional vector"
        )

    validate_embeddings(
        query.reshape(1, -1)
    )

    embeddings = validate_embeddings(
        embeddings,
        expected_dimension=query.size
    )

    scores = embeddings @ query

    if not np.isfinite(scores).all():
        raise ValueError(
            "Dot product produced non-finite scores"
        )

    return scores
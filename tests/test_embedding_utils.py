import numpy as np
import pytest

from src.embeddings.embedding_utils import (
    iter_batches,
    validate_embeddings,
    normalize_embeddings,
    cosine_similarity,
    dot_product_similarity
)


def test_iter_batches():

    items = list(range(10))

    batches = list(
        iter_batches(items, 4)
    )

    assert batches == [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9]
    ]


def test_empty_batches():

    assert list(
        iter_batches([], 4)
    ) == []


def test_invalid_batch_size():

    with pytest.raises(ValueError):

        list(iter_batches([1, 2], 0))


def test_validate_embeddings():

    embeddings = np.array([
        [0.6, 0.8],
        [1.0, 0.0]
    ])

    result = validate_embeddings(
        embeddings,
        expected_dimension=2,
        expected_count=2,
        normalized=True
    )

    assert result.shape == (2, 2)

    assert result.dtype == np.float32


def test_invalid_dimension():

    with pytest.raises(ValueError):

        validate_embeddings(
            np.ones((3, 384)),
            expected_dimension=512
        )


def test_invalid_count():

    with pytest.raises(ValueError):

        validate_embeddings(
            np.ones((3, 384)),
            expected_count=4
        )


@pytest.mark.parametrize(
    "embeddings",
    [
        np.array([1.0, 2.0]),
        np.array([[np.nan, 1.0]]),
        np.array([[np.inf, 1.0]]),
        np.array([[0.0, 0.0]]),
        np.empty((3, 0))
    ]
)
def test_invalid_embeddings(embeddings):

    with pytest.raises(ValueError):

        validate_embeddings(embeddings)


def test_empty_embedding_matrix():

    result = validate_embeddings(
        np.empty((0, 384)),
        expected_dimension=384,
        expected_count=0
    )

    assert result.shape == (0, 384)


def test_normalize_embeddings():

    embeddings = np.array([
        [3.0, 4.0],
        [5.0, 12.0]
    ])

    result = normalize_embeddings(
        embeddings
    )

    norms = np.linalg.norm(
        result,
        axis=1
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-5
    )

    assert np.allclose(
        result[0],
        [0.6, 0.8]
    )

    assert result.dtype == np.float32


def test_invalid_normalization():

    with pytest.raises(ValueError):

        validate_embeddings(
            np.array([[3.0, 4.0]]),
            normalized=True
        )


def test_cosine_similarity():

    query = np.array([1.0, 0.0])

    embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0]
    ])

    scores = cosine_similarity(
        query,
        embeddings
    )

    assert np.allclose(
        scores,
        [1.0, 0.0, -1.0]
    )


def test_cosine_unnormalized():

    query = np.array([3.0, 4.0])

    embeddings = np.array([
        [6.0, 8.0],
        [-3.0, -4.0]
    ])

    scores = cosine_similarity(
        query,
        embeddings
    )

    assert np.allclose(
        scores,
        [1.0, -1.0]
    )


def test_dot_product_similarity():

    query = np.array([2.0, 3.0])

    embeddings = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    scores = dot_product_similarity(
        query,
        embeddings
    )

    assert np.allclose(
        scores,
        [8.0, 18.0]
    )


def test_similarity_equivalence():

    query = np.array([0.6, 0.8])

    embeddings = normalize_embeddings(
        np.array([
            [1.0, 2.0],
            [3.0, 4.0]
        ])
    )

    cosine_scores = cosine_similarity(
        query,
        embeddings
    )

    dot_scores = dot_product_similarity(
        query,
        embeddings
    )

    assert np.allclose(
        cosine_scores,
        dot_scores,
        atol=1e-5
    )


def test_similarity_dimension_mismatch():

    with pytest.raises(ValueError):

        cosine_similarity(
            np.ones(384),
            np.ones((3, 512))
        )


def test_zero_query_vector():

    with pytest.raises(ValueError):

        cosine_similarity(
            np.zeros(2),
            np.ones((3, 2))
        )
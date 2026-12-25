import numpy as np
import pytest

from src.embeddings import TextEmbedder

from src.embeddings.text_embedder import (
    load_text_model
)

from src.embeddings.embedding_utils import (
    resolve_device
)


@pytest.fixture(scope="module")
def embedder():

    return TextEmbedder(
        device="cpu",
        normalize=True
    )


def test_embedding_dimension(embedder):

    assert embedder.dimension == 384


def test_document_embeddings(embedder):

    texts = [
        "Machine learning is useful.",
        "Deep learning uses neural networks."
    ]

    embeddings = embedder.embed_documents(texts)

    assert embeddings.shape == (2, 384)

    assert embeddings.dtype == np.float32

    assert np.isfinite(embeddings).all()


def test_query_embedding(embedder):

    embedding = embedder.embed_query(
        "What is machine learning?"
    )

    assert embedding.shape == (384,)


def test_embedding_normalization(embedder):

    embeddings = embedder.embed_documents([
        "Artificial intelligence",
        "Machine learning"
    ])

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-5
    )


def test_semantic_similarity(embedder):

    query = embedder.embed_query(
        "Machine learning algorithms"
    )

    embeddings = embedder.embed_documents([
        "Algorithms used in machine learning",
        "Football stadium and players"
    ])

    scores = embeddings @ query

    assert scores[0] > scores[1]


def test_empty_documents(embedder):

    embeddings = embedder.embed_documents([])

    assert embeddings.shape == (0, 384)


def test_empty_query(embedder):

    with pytest.raises(ValueError):

        embedder.embed_query("   ")


def test_oversized_text(embedder):

    text = "machine learning " * 500

    with pytest.raises(ValueError):

        embedder.embed_query(text)


def test_model_cache(embedder):

    first = load_text_model(
        embedder.model_name,
        embedder.device
    )

    second = load_text_model(
        embedder.model_name,
        embedder.device
    )

    assert first is second


def test_invalid_device():

    with pytest.raises(ValueError):

        resolve_device("invalid_device")


def test_invalid_batch_size():

    with pytest.raises(ValueError):

        TextEmbedder(batch_size=0)


from PIL import Image

from src.embeddings import ImageEmbedder

from src.embeddings.image_embedder import (
    load_image_model
)


@pytest.fixture(scope="module")
def image_embedder():

    return ImageEmbedder(
        device="cpu",
        batch_size=2,
        normalize=True
    )


@pytest.fixture
def sample_images(tmp_path):

    paths = []

    colors = ["red", "green", "blue"]

    for index, color in enumerate(colors):

        path = tmp_path / f"image_{index}.png"

        image = Image.new(
            "RGB",
            (224, 224),
            color=color
        )

        image.save(path)

        paths.append(path)

    return paths


def test_image_embedding_dimension(image_embedder):

    assert image_embedder.dimension == 512


def test_image_embeddings(
    image_embedder,
    sample_images
):

    embeddings = image_embedder.embed_images(
        sample_images
    )

    assert embeddings.shape == (3, 512)

    assert embeddings.dtype == np.float32

    assert np.isfinite(embeddings).all()


def test_image_embedding_normalization(
    image_embedder,
    sample_images
):

    embeddings = image_embedder.embed_images(
        sample_images
    )

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-5
    )


def test_clip_query_embedding(image_embedder):

    embedding = image_embedder.embed_query(
        "A red car"
    )

    assert embedding.shape == (512,)

    assert np.isfinite(embedding).all()

    assert np.isclose(
        np.linalg.norm(embedding),
        1.0,
        atol=1e-5
    )


def test_image_to_image_similarity(
    image_embedder,
    sample_images
):

    embeddings = image_embedder.embed_images(
        sample_images
    )

    query = embeddings[0]

    scores = embeddings @ query

    assert np.isclose(
        scores[0],
        1.0,
        atol=1e-5
    )

    assert scores[0] > scores[1]

    assert scores[0] > scores[2]


def test_cross_modal_embedding(
    image_embedder,
    sample_images
):

    images = image_embedder.embed_images(
        sample_images
    )

    query = image_embedder.embed_query(
        "The color red"
    )

    scores = images @ query

    assert scores.shape == (3,)

    assert np.isfinite(scores).all()


def test_empty_images(image_embedder):

    embeddings = image_embedder.embed_images([])

    assert embeddings.shape == (0, 512)


def test_missing_image(
    image_embedder,
    tmp_path
):

    with pytest.raises(FileNotFoundError):

        image_embedder.embed_images([
            tmp_path / "missing.png"
        ])


def test_invalid_clip_query(image_embedder):

    with pytest.raises(ValueError):

        image_embedder.embed_query("   ")


def test_oversized_clip_query(image_embedder):

    query = "machine learning " * 100

    with pytest.raises(ValueError):

        image_embedder.embed_query(query)


def test_image_model_cache(image_embedder):

    first = load_image_model(
        image_embedder.model_name,
        image_embedder.device
    )

    second = load_image_model(
        image_embedder.model_name,
        image_embedder.device
    )

    assert first is second


def test_grayscale_image(
    image_embedder,
    tmp_path
):

    path = tmp_path / "grayscale.png"

    Image.new(
        "L",
        (224, 224),
        color=128
    ).save(path)

    image = image_embedder.load_image(path)

    assert image.mode == "RGB"


import json

from langchain_core.documents import Document

from src.embeddings import EmbeddingRecord


@pytest.fixture
def sample_record():

    return EmbeddingRecord(
        chunk_id="chunk_001",
        vector=np.array([0.6, 0.8]),
        content="Machine learning",
        metadata={
            "source": "sample.pdf",
            "page": 1,
            "content_type": "text"
        },
        modality="text",
        model_name="test-model",
        normalized=True
    )


def test_embedding_record(sample_record):

    assert sample_record.chunk_id == "chunk_001"

    assert sample_record.dimension == 2

    assert sample_record.modality == "text"

    assert sample_record.vector.dtype == np.float32

    assert sample_record.content_type == "text"


def test_record_from_document():

    document = Document(
        page_content="Sample content",
        metadata={
            "chunk_id": "chunk_002",
            "source": "sample.pdf",
            "page": 2,
            "content_type": "text"
        }
    )

    record = EmbeddingRecord.from_document(
        document=document,
        vector=np.array([0.6, 0.8]),
        modality="text",
        model_name="test-model",
        normalized=True
    )

    assert record.chunk_id == "chunk_002"

    assert record.content == document.page_content

    assert record.metadata == document.metadata


def test_record_serialization(sample_record):

    data = sample_record.to_dict()

    assert isinstance(data["vector"], list)

    assert data["dimension"] == 2

    # Verify JSON compatibility for this record.
    json.dumps(data)


@pytest.mark.parametrize(
    "vector",
    [
        np.array([]),
        np.array([[0.6, 0.8]]),
        np.array([np.nan, 0.8]),
        np.array([np.inf, 0.8]),
        np.array([0.0, 0.0])
    ]
)
def test_invalid_record_vector(vector):

    with pytest.raises(ValueError):

        EmbeddingRecord(
            chunk_id="chunk_003",
            vector=vector,
            content="Sample",
            metadata={},
            modality="text",
            model_name="test-model",
            normalized=False
        )


def test_missing_chunk_id():

    document = Document(
        page_content="Sample content"
    )

    with pytest.raises(ValueError):

        EmbeddingRecord.from_document(
            document=document,
            vector=np.array([0.6, 0.8]),
            modality="text",
            model_name="test-model",
            normalized=True
        )


def test_invalid_modality():

    with pytest.raises(ValueError):

        EmbeddingRecord(
            chunk_id="chunk_004",
            vector=np.array([0.6, 0.8]),
            content="Sample",
            metadata={},
            modality="audio",
            model_name="test-model",
            normalized=True
        )


def test_invalid_normalization():

    with pytest.raises(ValueError):

        EmbeddingRecord(
            chunk_id="chunk_005",
            vector=np.array([3.0, 4.0]),
            content="Sample",
            metadata={},
            modality="text",
            model_name="test-model",
            normalized=True
        )


def test_record_metadata_copy():

    metadata = {
        "source": "sample.pdf",
        "nested": {
            "page": 1
        }
    }

    vector = np.array([0.6, 0.8])

    record = EmbeddingRecord(
        chunk_id="chunk_006",
        vector=vector,
        content="Sample",
        metadata=metadata,
        modality="text",
        model_name="test-model",
        normalized=True
    )

    metadata["nested"]["page"] = 5

    vector[0] = 0

    assert record.metadata["nested"]["page"] == 1

    assert np.isclose(record.vector[0], 0.6)


def test_image_embedding_record():

    record = EmbeddingRecord(
        chunk_id="image_001",
        vector=np.array([0.6, 0.8]),
        content="",
        metadata={
            "content_type": "image",
            "image_path": "storage/images/sample.png"
        },
        modality="image",
        model_name="test-image-model",
        normalized=True
    )

    assert record.modality == "image"

    assert record.content_type == "image"

    assert record.content == ""


def test_mismatched_chunk_id():

    with pytest.raises(ValueError):

        EmbeddingRecord(
            chunk_id="chunk_007",
            vector=np.array([0.6, 0.8]),
            content="Sample",
            metadata={
                "chunk_id": "different_id"
            },
            modality="text",
            model_name="test-model",
            normalized=True
        )
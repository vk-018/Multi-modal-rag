import pytest

from src.vectorstore import (
    BaseVectorStore,
    SearchResult
)


@pytest.fixture
def sample_result():

    return SearchResult(
        chunk_id="chunk_001",
        score=0.85,
        content="Machine learning fundamentals",
        metadata={
            "chunk_id": "chunk_001",
            "document_id": "document_001",
            "source": "sample.pdf",
            "page": 3,
            "content_type": "text"
        },
        modality="text",
        model_name=(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
    )


def test_search_result_creation(sample_result):

    assert sample_result.chunk_id == "chunk_001"

    assert sample_result.score == pytest.approx(0.85)

    assert sample_result.modality == "text"

    assert sample_result.content == (
        "Machine learning fundamentals"
    )


def test_search_result_properties(sample_result):

    assert sample_result.source == "sample.pdf"

    assert sample_result.page == 3

    assert sample_result.content_type == "text"


def test_search_result_to_dict(sample_result):

    result = sample_result.to_dict()

    assert isinstance(result, dict)

    assert result["chunk_id"] == "chunk_001"

    assert result["score"] == pytest.approx(0.85)

    assert result["metadata"]["page"] == 3


def test_metadata_independence(sample_result):

    result = sample_result.to_dict()

    result["metadata"]["page"] = 10

    assert sample_result.page == 3


def test_input_metadata_independence():

    metadata = {
        "source": "sample.pdf",
        "page": 1
    }

    result = SearchResult(
        chunk_id="chunk_001",
        score=0.8,
        content="Sample content",
        metadata=metadata,
        modality="text",
        model_name="test-model"
    )

    metadata["page"] = 5

    assert result.page == 1


def test_empty_chunk_id():

    with pytest.raises(ValueError):

        SearchResult(
            chunk_id="",
            score=0.8,
            content="Sample content",
            metadata={},
            modality="text",
            model_name="test-model"
        )


@pytest.mark.parametrize(
    "score",
    [
        float("nan"),
        float("inf"),
        float("-inf")
    ]
)
def test_invalid_score(score):

    with pytest.raises(ValueError):

        SearchResult(
            chunk_id="chunk_001",
            score=score,
            content="Sample content",
            metadata={},
            modality="text",
            model_name="test-model"
        )


def test_invalid_modality():

    with pytest.raises(ValueError):

        SearchResult(
            chunk_id="chunk_001",
            score=0.8,
            content="Sample content",
            metadata={},
            modality="audio",
            model_name="test-model"
        )


def test_image_search_result():

    result = SearchResult(
        chunk_id="image_001",
        score=0.32,
        content="",
        metadata={
            "content_type": "image",
            "image_path": "storage/images/sample.png"
        },
        modality="image",
        model_name="openai/clip-vit-base-patch32"
    )

    assert result.modality == "image"

    assert result.content_type == "image"

    assert result.content == ""


def test_empty_model_name():

    with pytest.raises(ValueError):

        SearchResult(
            chunk_id="chunk_001",
            score=0.8,
            content="Sample content",
            metadata={},
            modality="text",
            model_name=""
        )


def test_mismatched_chunk_id():

    with pytest.raises(ValueError):

        SearchResult(
            chunk_id="chunk_001",
            score=0.8,
            content="Sample content",
            metadata={
                "chunk_id": "chunk_002"
            },
            modality="text",
            model_name="test-model"
        )


def test_base_vectorstore_instantiation():

    with pytest.raises(TypeError):

        BaseVectorStore()


def test_incomplete_vectorstore():

    class IncompleteVectorStore(BaseVectorStore):

        def close(self):
            pass

    with pytest.raises(TypeError):

        IncompleteVectorStore()